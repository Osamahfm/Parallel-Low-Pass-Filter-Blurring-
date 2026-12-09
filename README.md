# Parallel Low-Pass Filter (Blurring)

Apply a Gaussian low-pass filter to an image either serially or by dividing its
rows among worker processes. Each partition includes halo rows equal to the
kernel radius; those extra rows are filtered but not included in the joined
output. This preserves the serial result at partition boundaries.

## Requirements

- Python 3.10 or later
- NumPy
- OpenCV for Python

Install dependencies from the project directory:

```powershell
python -m pip install -r requirements.txt
```

## Run

Use the parallel implementation (default: a 21 x 21 kernel, sigma 5, up to four
workers):

```powershell
python parallel_low_pass.py input.jpg blurred.jpg
```

Choose a worker count and filter settings:

```powershell
python parallel_low_pass.py input.jpg blurred.jpg --workers 2 --kernel-size 21 --sigma 5
```

Run the serial implementation:

```powershell
python parallel_low_pass.py input.jpg blurred.jpg --serial
```

Run a median-timing benchmark for available counts among 1, 2, and 4 workers;
the repeat count is required, and process startup is included in each parallel
measurement:

```powershell
python parallel_low_pass.py input.jpg blurred.jpg --benchmark 7
```

The benchmark performs an untimed warm-up before each measurement set, then
reports serial and parallel median times, speedup, and parallel efficiency.
Process startup is still included in each measured parallel run. Small images
may run slower in parallel because startup and data transfer can outweigh the
filtering work.

## Test

```powershell
python -m unittest -v
```

The reusable functions `sequential_blur`, `parallel_blur`, and `benchmark` can
also be imported from `parallel_low_pass.py`.
