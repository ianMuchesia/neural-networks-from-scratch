# Neural Networks From Scratch

A educational implementation of neural networks built from first principles using NumPy, with comprehensive mathematical derivations and proofs.

## Overview

This project demonstrates how neural networks work by implementing them without high-level frameworks. It includes single neurons, dense layers, and multi-layer networks with detailed mathematical documentation.

## Features

- **Single Neuron Implementation**: Logistic regression with forward/backward propagation
- **Dense Layers**: Modular layer class with ReLU and sigmoid activations
- **Multi-layer Networks**: Two-layer neural network with softmax output
- **Mathematical Proofs**: Handwritten derivations for backpropagation and gradient descent
- **Interactive Notebooks**: Jupyter notebooks for experimentation and testing

## Project Structure

- `src/single_neuron.py` - Single neuron with gradient descent
- `src/layers.py` - Dense layer implementation with activations
- `src/network.py` - Multi-layer network architecture
- `src/neural_networks.py` - Full network with softmax classification
- `math-notes/` - Mathematical derivations and vectorization proofs
- `notebooks/` - Interactive experiments and tests

## Requirements

Install dependencies: `pip install -r requirements.txt`
- NumPy, Matplotlib

## Usage

Run experiments in the notebooks or import modules from `src/` to build custom architectures.