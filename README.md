# Neural Network From Scratch (C++)

This repository contains an implementation of a fully connected Artificial Neural Network written entirely in **C++**, without using any external machine learning libraries.  
The project focuses on understanding the internal mechanics of neural networks by implementing every core component manually.

---

## Features

### Tensor Operations
Custom tensor utilities implemented from scratch:
- Addition
- Subtraction
- Matrix multiplication
- Transpose
- Dot product
- Flatten
- Reshape
- Zeros
- Ones
- Random initialization

---

### Weight Initialization
- He initialization
- Xavier initialization

---

### Activation Functions
- ReLU
- Sigmoid

---

### Loss Functions
- Mean Absolute Error (MAE)
- Binary Cross Entropy (BCE)

---

### Neural Network Pipeline
- Forward propagation across multiple layers
- Backpropagation with proper gradient computation
- Gradient descent–based weight and bias updates
- Epoch-based training loop with loss tracking

---

## Entry Point

The main training and execution logic is located in `forward_pass.cpp` But This file is filled with personal comments  and unstructured code without formatting.
To view code with Format and without comments , look into `MAIN.cpp`.
This file acts as the primary entry point and contains the formatted and uncommented implementation for:

- Defining the neural network architecture
- Initializing weights and biases
- Performing forward propagation
- Computing losses
- Executing backpropagation
- Updating weights using gradient descent
- Training the network across multiple epochs

## Purpose

This project is intended for educational  purposes, focusing on understanding neural network internals rather than performance optimization. It demonstrates how modern deep learning concepts can be implemented at a low level using standard C++.

## Status

Core components including tensor operations, forward propagation, backward propagation, and training are fully implemented and functional.

## Resources 

- https://machinelearningmastery.com/introduction-to-backpropagation-algorithm/  
- https://towardsdatascience.com/weight-initialization-techniques-in-neural-networks-26c649eb3b78  
- https://www.deeplearning.ai/ai-notes/forward-and-backward-propagation/
- A lot of videos from youtube.To Get deeper appraoch.
- Most videos from CampusX
- Forward Propagation explanation by CampusX: https://www.youtube.com/watch?v=7MuiScUkboE 
- Weight Initialization Techniques (He & Xavier) by CampusX: https://www.youtube.com/watch?v=2MSY0HwH5Ss 
- Activation Functions (ReLU, Sigmoid, Tanh) by CampusX: https://www.youtube.com/watch?v=7LcUkgzx3AY 
- Backpropagation Part 1 (The What?) by CampusX: https://www.youtube.com/watch?v=6M1wWQmcUjQ
- Backpropagation Part 2 (The How) by CampusX: https://www.youtube.com/watch?v=ma6hWrU-LaI 

## Note

Feel Free to fork it or change it however you like. Also Kindly star The repositery if you like it.

- 16th December
