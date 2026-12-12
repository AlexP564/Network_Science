# NetworkScience



## Install Snap-StanFord:

The official `snap-stanford` package on PyPI is not compatible with Python versions 3.10 and newer, leading to installation errors. The most reliable solution is to create a Conda environment using a compatible Python version, such as **Python 3.9**.

### Installation Steps

1.  **Create** a new Conda environment named `snap-py39` using **Python 3.9**:
    ```bash
    conda create --name snap-py39 python=3.9
    ```

2.  **Activate** the new environment:
    ```bash
    conda activate snap-py39
    ```

3.  **Install** the Snap-Stanford package using `pip`:
    ```bash
    pip install snap-stanford
    ```

### Snap Documentation:
https://snap.stanford.edu/snappy/doc/reference/index-ref.html

### Dataset:
NoteID should be the same as the Product ID
For me (Kai) opening the metadata.txt in VsCode crashes it 