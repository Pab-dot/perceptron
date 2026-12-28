extern crate nalgebra;
use std::{error::Error, f64::consts};

use nalgebra::{DMatrix, DVector};

const PHI: f64 = consts::GOLDEN_RATIO;

pub struct DataSet {
    inputs: DMatrix<f64>,
    targets: DVector<f64>,
}

impl DataSet {
    pub fn training_data_set() -> Self {
        let inputs_data = vec![1.0, 2.0, 4.0, 5.0, 2.0, 1.0, 5.0, 3.0];
        let inputs = DMatrix::from_row_slice(4, 2, &inputs_data);
        let targets = DVector::from_vec(vec![0.0, 1.0, 0.0, 1.0]);

        DataSet { inputs, targets }
    }

    pub fn test_data_set() -> Self {
        let inputs_data = vec![1.0, 2.0, 4.0, 5.0, 2.0, 1.0, 5.0, 3.0];
        let inputs = DMatrix::from_row_slice(4, 2, &inputs_data);
        let targets = DVector::from_vec(vec![0.0, 1.0, 0.0, 1.0]);

        DataSet { inputs, targets }
    }
}

pub struct Perceptron {
    weights: DVector<f64>,
    bias: f64,
    input_size: usize,
}

impl Perceptron {
    pub fn new(input_size: usize) -> Self {
        let weights = DVector::from_element(input_size, 0.5);
        Perceptron {
            weights,
            bias: 0.5,
            input_size,
        }
    }

    pub fn train(
        &mut self,
        data_set: &DataSet,
        max_epochs: usize,
        tolerance: f64,
        max_alpha: f64,
    ) -> Result<(), Box<dyn Error>> {
        println!("Starting error: {:.4}", self.calculate_loss(data_set)?);

        for epoch in 0..max_epochs {
            let (gradient_weights, gradient_bias) = self.calculate_gradient(data_set)?;

            let direction_weights = -gradient_weights.clone();
            let direction_bias = -gradient_bias;

            if gradient_weights.norm() < tolerance && gradient_bias.abs() < tolerance {
                print!("Convergence achieved.");
                break;
            }

            let weights_k = self.weights.clone();
            let bias_k = self.bias;
            let data_set_ref = data_set;

            let phi = |alpha: f64| {
                let temp_w = weights_k.clone() + alpha * &direction_weights;
                let temp_b = bias_k + alpha * direction_bias;

                let temp_perceptron = Perceptron {
                    weights: temp_w,
                    bias: temp_b,
                    input_size: self.input_size,
                };
                temp_perceptron.calculate_loss(data_set_ref)
            };
            let alpha_star = self.golden_section_search(phi, 0.0, max_alpha, tolerance)?;

            self.weights += alpha_star * direction_weights;
            self.bias += alpha_star * direction_bias;

            let current_loss = self.calculate_loss(data_set)?;
            if epoch % 50 == 0 {
                println!("Epoch {}: Error = {:.6}", epoch, current_loss);
            }
        }
        Ok(())
    }

    pub fn analyze_performance(
        &self,
        data_set: &DataSet,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let num_samples = data_set.inputs.nrows();
        let current_loss = self.calculate_loss(data_set)?;
        let mut correct_predictions = 0;

        for i in 0..num_samples {
            let input_row = data_set.inputs.row(i).transpose();
            let target = data_set.targets[i];

            let prediction = self.predict_one(&input_row)?;
            let classified_output = if prediction >= 0.5 { 1.0 } else { 0.0 };

            if classified_output == target {
                correct_predictions += 1;
            }
        }

        let accuracy = (correct_predictions as f64 / num_samples as f64) * 100.0;

        println!("Weights: {}", self.weights.transpose());
        println!("Bias: {:.4}", self.bias);
        println!("Total loss: {:.6}", current_loss);
        println!(
            "Accuracy: {:.2}% ({}/{})",
            accuracy, correct_predictions, num_samples
        );
        println!("");
        Ok(())
    }

    fn predict_one(&self, input: &DVector<f64>) -> Result<f64, Box<dyn Error>> {
        if input.len() != self.input_size {
            return Err(format!("input vector size doesn't match perceprtrons size").into());
        }
        Ok(Self::sigmoid(self, self.weights.dot(input) + self.bias))
    }

    fn calculate_loss(&self, data_set: &DataSet) -> Result<f64, Box<dyn Error>> {
        let dots = data_set.inputs.nrows();
        let mut total_loss = 0.0;

        for i in 0..dots {
            let dot = data_set.inputs.row(i).transpose();
            let target = data_set.targets[i];

            let prediction = self.predict_one(&dot);
            let error = target - prediction?;

            total_loss += 0.5 * error.powi(2);
        }

        Ok(total_loss / dots as f64)
    }

    fn calculate_gradient(
        &self,
        data_set: &DataSet,
    ) -> Result<(DVector<f64>, f64), Box<dyn Error>> {
        let dots = data_set.inputs.nrows();
        let mut gradient_weights = DVector::zeros(self.input_size);
        let mut gradient_bias = 0.0;

        for i in 0..dots {
            let input_row = data_set.inputs.row(i).transpose();
            let target = data_set.targets[i];
            let prediction = self.predict_one(&input_row)?;

            let error_term = prediction - target;
            let delta = error_term * self.sigmoid_derivative(prediction);

            gradient_weights += delta * input_row;
            gradient_bias += delta;
        }

        Ok((
            gradient_weights / (dots as f64),
            gradient_bias / (dots as f64),
        ))
    }

    fn golden_section_search<F>(
        &self,
        phi: F,
        mut a: f64,
        mut b: f64,
        tolerance: f64,
    ) -> Result<f64, Box<dyn Error>>
    where
        F: Fn(f64) -> Result<f64, Box<dyn Error>>,
    {
        let mut x1 = b - (b - a) / PHI;
        let mut x2 = a + (b - a) / PHI;

        let mut f1 = phi(x1)?;
        let mut f2 = phi(x2)?;

        while (b - a).abs() > tolerance {
            if f1 < f2 {
                b = x2;
                x2 = x1;
                f2 = f1;
                x1 = b - (b - a) / PHI;
                f1 = phi(x1)?;
            } else {
                a = x1;
                x1 = x2;
                f1 = f2;
                x2 = a + (b - a) / PHI;
                f2 = phi(x2)?;
            }
        }

        Ok((a + b) / 2.0)
    }

    fn sigmoid(&self, z: f64) -> f64 {
        1.0 / (1.0 + (-z).exp())
    }

    fn sigmoid_derivative(&self, output: f64) -> f64 {
        output * (1.0 - output)
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let training_data = DataSet::training_data_set();
    let test_data = DataSet::test_data_set();
    let mut perceptron = Perceptron::new(training_data.inputs.ncols());
    perceptron.analyze_performance(&test_data)?;

    let max_epochs = 500;
    let tolerance = 1e-4;
    let max_alpha = 10.0;

    println!("\nTraining start(Epochs: {})\n", max_epochs);
    perceptron.train(&training_data, max_epochs, tolerance, max_alpha)?;
    println!("\nTraining end\n");

    perceptron.analyze_performance(&test_data)?;
    Ok(())
}
