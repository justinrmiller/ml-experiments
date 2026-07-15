# Training PyTorch Models with GitHub Actions Workflow Dispatch

July 15, 2026

This blog post covers the setup I've been using in [ml-experiments](https://github.com/justinrmiller/ml-experiments) to train and evaluate PyTorch models on GitHub Actions. It will cover:

1. The file layout convention that lets one workflow run any model by name
2. The workflow_dispatch workflow and its inputs
3. The shared network definition and train/test loop
4. The training scripts
5. The evaluation scripts

There's also a beans model in the repo that fine-tunes a Vision Transformer with the Hugging Face Trainer. That one's big enough to be its own post, so it's left as an exercise to the reader for now :)

## Layout

The repo is small, here's everything that matters:

```
model_fashion_train.py
model_fashion_evaluate.py
model_mnist_train.py
model_mnist_evaluate.py
model_beans_train.py
model_beans_evaluate.py
shared/mnist_neural_network.py
.github/workflows/model_runner.yaml
requirements.txt
```

The convention is a pair of scripts per model, `model_<name>_train.py` and `model_<name>_evaluate.py`. That's the entire contract, if both files exist for a given name the workflow can run it.

Dependencies are pinned in [requirements.txt](https://github.com/justinrmiller/ml-experiments/blob/main/requirements.txt):

```
datasets==2.8.0
evaluate==0.4.0
scikit-learn==1.2.1
torch==1.13.1
torchvision==0.14.1
transformers==4.26.0
```

(datasets, evaluate, and transformers are only there for the beans model, the fashion and mnist models just need torch and torchvision.)

## Workflow

Here's the whole definition, from [.github/workflows/model_runner.yaml](https://github.com/justinrmiller/ml-experiments/blob/main/.github/workflows/model_runner.yaml):

```yaml
name: Model Runner

# on: [push]

# Allows you to run this workflow manually from the Actions tab
on:
  workflow_dispatch:
    inputs:
      model_name:
        description: "model name"
        default: "fashion"
        type: choice
        options:
          - fashion
          - mnist
          - beans
      batch_size:
        description: "batch size"
        default: "64"
        type: "string"
      epochs:
        description: "epochs"
        default: "5"
        type: "string"


jobs:
  build:

    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.8"]

    steps:
      - uses: actions/checkout@v3
      - name: Set up Python ${{ matrix.python-version }}
        uses: actions/setup-python@v4
        with:
          python-version: ${{ matrix.python-version }}
      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install flake8 pytest
          if [ -f requirements.txt ]; then pip install -r requirements.txt; fi
      - name: Train model
        run: |
          python model_${{ inputs.model_name }}_train.py ${{ inputs.batch_size }} ${{ inputs.epochs }}
      - name: Evaluate model
        run: |
          python model_${{ inputs.model_name }}_evaluate.py ${{ inputs.batch_size }}
```

A few things to notice here.

The only trigger is workflow_dispatch, so nothing trains automatically. The commented out `# on: [push]` is from an earlier iteration that trained a model on every commit, which gets old fast on a repo where most commits don't touch the models.

The model name is a choice input, so the Actions UI renders it as a dropdown of fashion, mnist, and beans. Batch size and epochs are strings, the scripts convert them with `int()` on the other side.

The interpolation in the run steps is what does the routing. Selecting mnist with the defaults runs `python model_mnist_train.py 64 5` followed by `python model_mnist_evaluate.py 64`. Adding a new model doesn't require touching the steps at all, just a new entry in the options list and a matching pair of scripts.

Keep in mind that train and evaluate run in the same job, so the `.pth` file written by the trainer is still sitting in the workspace when evaluation starts. Nothing gets uploaded as an artifact, once the job ends the model is gone. (Also, the install step grabs flake8 and pytest, neither of which is ever run, presumably left over from a starter workflow.)

## Shared module

The fashion and mnist models use the same network, both datasets are 28x28 grayscale images with ten classes so one definition covers both. Here it is, from [shared/mnist_neural_network.py](https://github.com/justinrmiller/ml-experiments/blob/main/shared/mnist_neural_network.py):

```python
# Define model
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits
```

Printing the model gives:

```
NeuralNetwork(
  (flatten): Flatten(start_dim=1, end_dim=-1)
  (linear_relu_stack): Sequential(
    (0): Linear(in_features=784, out_features=512, bias=True)
    (1): ReLU()
    (2): Linear(in_features=512, out_features=512, bias=True)
    (3): ReLU()
    (4): Linear(in_features=512, out_features=10, bias=True)
  )
)
```

The train and test loops live in the same file:

```python
def train(device, dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test(device, dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")
```

Notice how `train` prints the loss every 100 batches and `test` prints accuracy and average loss over the whole test set. That's the entirety of the metrics reporting, everything else you'd want has to come from reading the workflow logs.

## Training

Let's take a look at [model_mnist_train.py](https://github.com/justinrmiller/ml-experiments/blob/main/model_mnist_train.py). It starts with an argv check (the workflow always passes both arguments, this is for running it locally):

```python
if len(sys.argv) - 1 != 2:
    print("usage: python model_mnist_train.py <batch_size: 64> <epochs: 5>")
    sys.exit(1)

batch_size = int(sys.argv[1])
epochs = int(sys.argv[2])
model_name = "mnist"
```

Then it pulls the dataset via torchvision, normalizing with the usual MNIST mean and standard deviation:

```python
# Download training data from open datasets.
training_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=Compose([
        ToTensor(),
        Normalize(
            (0.1307,), (0.3081,))
        ]
    )
)
```

The fashion trainer ([model_fashion_train.py](https://github.com/justinrmiller/ml-experiments/blob/main/model_fashion_train.py)) is the same script with a different dataset and no `Normalize`, it just uses `transform=ToTensor()`.

Device selection is a one-liner:

```python
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using {device} device")
```

The mps branch is there for running locally on Apple silicon. On a GitHub-hosted ubuntu-latest runner this always falls through to cpu, which is fine for a network this size.

The rest is the loop and the save:

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(device, train_dataloader, model, loss_fn, optimizer)
    test(device, test_dataloader, model, loss_fn)

print("Training completed!")

# Save model
torch.save(model.state_dict(), f"{model_name}.pth")
print(f"Saved PyTorch Model State to {model_name}.pth")
```

It saves the state dict rather than the whole model, so the evaluate script has to construct a `NeuralNetwork` itself before loading. `*.pth` and `data/` are both in the .gitignore, nothing produced by a run is meant to be committed.

## Evaluation

Here's the core of [model_mnist_evaluate.py](https://github.com/justinrmiller/ml-experiments/blob/main/model_mnist_evaluate.py):

```python
model = NeuralNetwork()
model.load_state_dict(torch.load(f"{model_name}.pth"))

# verification
model.eval()

correct_count = 0
total_count = 0

for t in test_data:
    x, y = t[0], t[1]
    with torch.no_grad():
        pred = model(x)
        predicted, actual = pred[0].argmax(0).item(), y
        # print(f'Predicted: "{predicted}", Actual: "{actual}"')
        if predicted == actual:
            correct_count += 1
        total_count += 1

print("\nStats\n=============")
print(f"Correct Count: {correct_count}")
print(f"Incorrect Count: {total_count - correct_count}")
print(f"Total Count: {total_count}")
```

Notice how it iterates over `test_data` directly rather than the DataLoader, one forward pass per example. (It does build a DataLoader at the top of the script, but only to print the tensor shapes of the first batch and move on.) It also re-downloads the test set with `download=True` even though the train step already fetched it, which works because both steps share the same workspace and `data/` directory.

The fashion version ([model_fashion_evaluate.py](https://github.com/justinrmiller/ml-experiments/blob/main/model_fashion_evaluate.py)) is the same loop with a class name mapping, and its per-example print is not commented out:

```python
classes = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
```

```python
        predicted, actual = classes[pred[0].argmax(0)], classes[y]
        print(f'Predicted: "{predicted}", Actual: "{actual}"')
```

So the fashion evaluation log gets one Predicted/Actual line per test example before the final counts, which makes for a long log but is handy for eyeballing what kind of mistakes the model makes.

To run the whole thing end to end: fork the repo, go to Actions, select "Model Runner", hit "Run workflow", and pick a model name. In the train step's log, look for the `loss:` lines every 100 batches and the per-epoch `Test Error` accuracy, then check the evaluate step for the correct/incorrect counts at the end.

## Further reading

1. [Events that trigger workflows: workflow_dispatch](https://docs.github.com/en/actions/using-workflows/events-that-trigger-workflows#workflow_dispatch)
2. [PyTorch Quickstart tutorial](https://pytorch.org/tutorials/beginner/basics/quickstart_tutorial.html) (the network and train/test loop here will look familiar if you've been through it)
3. [PyTorch: Saving and Loading Models](https://pytorch.org/tutorials/beginner/saving_loading_models.html)
4. [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)
5. [torchvision.datasets](https://pytorch.org/vision/stable/datasets.html)
