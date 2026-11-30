# Viva Prep — questions answered from OUR code

**Q: Why no TensorFlow / scikit-learn?**
Because the project is about understanding. Every operation — matrix multiply, ReLU, softmax, gradient — is written by us in NumPy, so there is nothing hidden inside a library call.

**Q: What does the network look like?**
784 inputs (28×28 pixels) → 128 ReLU → 64 ReLU → 10 softmax outputs. One output per digit; softmax turns scores into probabilities that sum to 1.

**Q: Explain backpropagation in one minute.**
Forward pass makes a prediction. Cross-entropy loss measures the error. Backpropagation applies the chain rule layer by layer, from output back to input, to find how much each weight contributed to the error. Gradient descent then nudges each weight opposite its gradient, scaled by the learning rate. Repeat over mini-batches for several epochs and the loss falls.

**Q: Why ReLU? Why softmax only at the output?**
ReLU is cheap and avoids the vanishing-gradient problem of sigmoid in hidden layers. Softmax at the output gives a probability distribution over the 10 digits, which pairs directly with cross-entropy loss.

**Q: What is He initialisation and why not zeros?**
Weights start as small random values scaled by sqrt(2/fan-in), which keeps signal variance stable through ReLU layers. All-zero weights would make every neuron learn the same thing (symmetry problem).

**Q: Why centre the drawn digit before predicting?**
MNIST digits are centred by their centre of mass. A digit drawn in a corner of the canvas looks different to the network, so the demo recentres every drawing the same way before the forward pass.

**Q: Your accuracy?**
See README — measured on the 10,000-image MNIST test set (target ≥ 95%; actual figure recorded after the training run).

**Q: How would you add letters?**
Train the same architecture on EMNIST with a 36-unit output layer (10 digits + 26 letters). No code change except the output size and the dataset.
