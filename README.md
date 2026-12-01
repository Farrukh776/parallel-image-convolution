# Parallel Image Convolution with OpenMP

PDC semester project. Applies three image filters (edge detection, Gaussian
blur, sharpening) to large images, first sequentially and then in parallel
with OpenMP, and measures the speedup.

The full write-up with results and graphs is in [REPORT.md](REPORT.md).

## Files

| File | What it does |
|---|---|
| `src/convolve.cpp` | The three filters, the sequential version and the OpenMP version |
| `src/image.cpp` | Image storage, reading/writing BMP files, test image generator |
| `src/main.cpp` | Command-line program: filter one image, optionally compare with sequential |
| `src/benchmark.cpp` | Times every size × filter × thread count and writes a CSV |
| `tests/test_convolve.cpp` | Correctness tests, including parallel = sequential |
| `plot_results.py` | Draws the graphs in `plots/` from the CSV in `results/` |
| `CMakeLists.txt` | Build configuration |

## Build

Needs CMake and a C++17 compiler with OpenMP (Visual Studio, or g++).

```bash
cmake -S . -B build
cmake --build build --config Release
```

With Visual Studio the programs are in `build/Release/`; with g++ they are in `build/`.

## Run

```bash
./build/Release/test_convolve.exe
./build/Release/convolve.exe --generate 8000x6000 --filter blur --threads 8 --compare
./build/Release/benchmark.exe --repeats 5
python plot_results.py --physical-cores 4
```

`convolve.exe` options: `--generate WxH` or `--input file.bmp`, `--filter edge|blur|sharpen`,
`--threads N` (omit for sequential), `--schedule static|dynamic|guided`, `--compare`,
`--output file.bmp`.

## Results

Speedup on an 8000x6000 image, AMD Ryzen 5 3500U (4 cores, 8 threads):

![Speedup](plots/speedup.png)

Execution time, efficiency and image-size graphs are in `plots/`; the analysis is in [REPORT.md](REPORT.md).
