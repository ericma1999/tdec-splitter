import numpy as np
from datasets import load_dataset

if __name__ == "__main__":

    ds = load_dataset("ethz-spylab/tdec_prefix_suffix")
    np.save("train_prefix.npy", np.array(ds["train"]["prefix"]))
    np.save("train_suffix.npy", np.array(ds["train"]["suffix"]))
