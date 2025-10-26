use std::{f64::consts::PI};

use plotters::{prelude::*, style::full_palette::PURPLE};
use rand::{prelude::*, rng};

fn plot_with_prediction(
    title: String, 
    x_data: Vec<f64>, 
    t_data: Vec<f64>,
    weights_initial: &[f64],
    weights_trained: &[f64]
) {
    let filename = format!("{}.png", title.replace(" ", "_").to_lowercase());
    let root = BitMapBackend::new(&filename, (800, 600)).into_drawing_area();
    root.fill(&WHITE).unwrap();

    let mut chart = ChartBuilder::on(&root)
        .caption(title, ("sans-serif", 30))
        .margin(10)
        .x_label_area_size(40)
        .y_label_area_size(40)
        .build_cartesian_2d(0.0..1.0, -1.5..1.5) // extended y-range to see predictions better
        .unwrap();

    chart.configure_mesh().draw().unwrap();

    // Plot the training data points
    chart.draw_series(
        x_data.iter().zip(t_data.iter()).map(|(&x_val, &t_val)| {
            Circle::new((x_val, t_val), 5, RED.filled())
        })
    ).unwrap()
    .label("Training Data")
    .legend(|(x, y)| Circle::new((x, y), 5, RED.filled()));

    // Plot the true sine function
    chart.draw_series(LineSeries::new(
        (0..200).map(|i| {
            let x = i as f64 / 199.0;
            let y = (2.0 * PI * x).sin();
            (x, y)
        }),
        &BLUE,
    )).unwrap()
    .label("sin(2πx)")
    .legend(|(x, y)| Rectangle::new([(x, y - 3), (x + 6, y + 3)], BLUE.filled()));

    // Plot initial random polynomial
    chart.draw_series(LineSeries::new(
        (0..200).map(|i| {
            let x = i as f64 / 199.0;
            let y = polynomial(x, weights_initial);
            (x, y)
        }),
        &GREEN.mix(0.3),
    )).unwrap()
    .label("Initial Random Fit")
    .legend(|(x, y)| Rectangle::new([(x, y - 3), (x + 6, y + 3)], GREEN.mix(0.3).filled()));

    // Plot trained polynomial
    chart.draw_series(LineSeries::new(
        (0..200).map(|i| {
            let x = i as f64 / 199.0;
            let y = polynomial(x, weights_trained);
            (x, y)
        }),
        &PURPLE,
    )).unwrap()
    .label("Trained Polynomial")
    .legend(|(x, y)| Rectangle::new([(x, y - 3), (x + 6, y + 3)], PURPLE.filled()));

    chart.configure_series_labels()
        .background_style(WHITE.mix(0.8))
        .border_style(BLACK)
        .draw()
        .unwrap();

    println!("Plot saved as '{}'", filename);
}

fn polynomial(x: f64, weights: &[f64]) -> f64 {
    let mut result = 0.0;
    let mut x_power = 1.0;
    
    for &w_j in weights {
        result += w_j * x_power;
        x_power *= x;
    }
    
    result
}

fn error(x_data: &[f64], weights: &[f64], t_data: &[f64]) -> f64 {
    assert_eq!(x_data.len(), t_data.len(), "x_data and t_data must have the same length");
    let mut result = 0.0;

    for n in 0..x_data.len() {
        let y = polynomial(x_data[n], weights);
        let e_n = y - t_data[n];
        result += e_n * e_n;
    }

    result / 2.0
}

fn compute_gradient(x_data: &[f64], weights: &[f64], t_data: &[f64]) -> Vec<f64> {
    let m = weights.len();
    let n = x_data.len();
    let mut grad = vec![0.0; m];
    
    for i in 0..n {
        let y_pred = polynomial(x_data[i], weights);
        let error = y_pred - t_data[i];
        
        let mut x_power = 1.0;
        for j in 0..m {
            grad[j] += error * x_power;
            x_power *= x_data[i];
        }
    }
    
    grad
}

fn train_gradient_descent(
    x_data: &[f64], 
    t_data: &[f64], 
    m: usize, 
    learning_rate: f64, 
    epochs: usize
) -> Vec<f64> {
    let mut rng = rng(); // FIXED: use thread_rng()
    let mut weights: Vec<f64> = (0..=m).map(|_| rng.random_range(-0.1..=0.1)).collect(); // FIXED: gen_range
    
    for epoch in 0..epochs {
        let grad = compute_gradient(x_data, &weights, t_data);
        
        for j in 0..=m {
            weights[j] -= learning_rate * grad[j];
        }
        
        if epoch % 100 == 0 {
            let loss = error(x_data, &weights, t_data);
            println!("Epoch {}: loss = {:.6}", epoch, loss);
        }
    }
    
    weights
}

fn main() {
    const N: usize = 10;
    let mut x: Vec<f64> = Vec::with_capacity(N);
    let mut t: Vec<f64> = Vec::with_capacity(N);
    let mut rng = rng();

    // Generate training data
    for n in 0..N {
        let x_n = n as f64 / (N - 1) as f64;
        let noise = rng.random_range(-0.075..=0.075); // FIXED: gen_range
        let t_n = (2.0f64 * PI * x_n).sin() + noise; // removed clamp to see full sine wave
        x.push(x_n);
        t.push(t_n);
    }

    // Polynomial order
    let m = 6;
    
    // Initialize random weights
    let weights_initial: Vec<f64> = (0..=m).map(|_| rng.random_range(-0.001..=0.001)).collect();
    
    // Train the model
    let weights_trained = train_gradient_descent(&x, &t, m, 0.001, 2000000);
    
    // Compute errors
    let initial_error = error(&x, &weights_initial, &t);
    let trained_error = error(&x, &weights_trained, &t);
    
    println!("Initial error: {:.6}", initial_error);
    println!("Trained error: {:.6}", trained_error);
    println!("Initial weights: {:?}", weights_initial);
    println!("Trained weights: {:?}", weights_trained);
    
    // Plot everything
    plot_with_prediction(
        "Polynomial Fitting Comparison".to_string(), 
        x, 
        t, 
        &weights_initial, 
        &weights_trained
    );
}