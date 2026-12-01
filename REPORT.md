# Parallel Image Convolution using OpenMP

Parallel and Distributed Computing (PDC), Semester Project Report

## Abstract

In this project we applied three image filters (edge detection, Gaussian blur and sharpening) to large images, first with a normal sequential program and then with a parallel version written in OpenMP. The parallel version splits the rows of the image between threads. On a 48 megapixel image it was about 2.5 times faster with 4 threads and between 3.6 and 3.9 times faster with 8 threads. In every test, the parallel output was exactly the same as the sequential output. We also found that efficiency drops as more threads are added, mostly because our laptop has only 4 physical cores.

## 1. Introduction

Image filters such as blur and edge detection work by doing the same small calculation for every pixel in the image. A 48 megapixel photo has 48 million pixels, and each pixel has three colour values, so a single filter means hundreds of millions of calculations. A normal program does these one at a time on one CPU core, while the other cores on the machine do nothing.

Our goal was to use OpenMP to share this work between all the cores and to measure how much faster it gets. The objectives from our proposal were:

1. Write a correct sequential version to use as the baseline.
2. Write an OpenMP version of the same filter.
3. Implement three filters: edge detection, Gaussian blur and sharpening.
4. Use images large enough that the timing differences are clear.
5. Measure execution time, speedup and efficiency for different numbers of threads and image sizes.

## 2. Background

### 2.1 What convolution is

An image is a grid of pixels, and each pixel has a brightness value from 0 (black) to 255 (white) for red, green and blue. Convolution replaces every pixel with a weighted sum of itself and its neighbours. The weights are stored in a small grid called the kernel, for example 3x3 or 5x5.

For a kernel K with radius r, the new value of the pixel at (x, y) is:

> O(x, y) = Σ Σ K(i, j) × I(x − i, y − j), where i and j both go from −r to r

Here I is the input image and O is the output image. We do this separately for the red, green and blue values. The result is rounded and kept between 0 and 255. At the border of the image some neighbours are missing, so we use the nearest pixel that is inside the image instead.

A small example: if a bright pixel with value 250 is surrounded by eight pixels with value 10, a simple 3x3 blur that averages all nine gives (8 × 10 + 250) / 9 = 37. The bright spot gets spread into its neighbours, which is what makes the image look blurred.

### 2.2 The three filters

| Filter | Kernel | Sum of weights | What it does |
| --- | --- | --- | --- |
| Edge detection | 3x3, 8 in the centre and −1 for the eight neighbours | 0 | Flat areas become black, only edges stay |
| Gaussian blur | 5x5, built from 1 4 6 4 1 in each direction, divided by 256 | 1 | Each pixel becomes a weighted average of its area |
| Sharpening | 3x3, 5 in the centre and −1 for the four direct neighbours | 1 | Makes differences between neighbours stronger |

Edge detection works because its weights add up to 0. If all nine pixels have the same value, the result is 0 (black). Where the brightness changes, the result is large and the pixel shows up white. The 3x3 filters need 9 multiplications per colour per pixel, while the 5x5 blur needs 25, so the blur is the slowest of the three.

## 3. Sequential implementation

We wrote the program in C++17 without any external libraries. Some decisions we made at this stage were important later for the parallel version:

- The image is stored as one long array of bytes (R, G, B, R, G, B and so on), row after row. This keeps each row together in memory.
- The filter reads from the input image and writes into a separate output image. If we wrote into the same image, later pixels would read neighbours that had already been changed.
- A function `convolve_row` calculates one full row of the output. The sequential version simply calls it for every row from top to bottom.

```cpp
Image convolve_sequential(const Image& input, const Kernel& kernel) {
    Image output(input.width, input.height);
    for (int y = 0; y < height; ++y)
        convolve_row(in, out, width, height, weights, kernel.size, y);
    return output;
}
```

Images are read and saved as 24-bit BMP files. We also wrote a small generator that creates test images of any size (colour gradients, a checkerboard, rings and some noise), so we could test large sizes without needing a dataset. Only the filtering step is timed; loading and saving the image are not included.

## 4. Parallel implementation with OpenMP

The parallel version is the same row loop with one OpenMP directive added:

```cpp
#pragma omp parallel for num_threads(num_threads) schedule(static)
for (int y = 0; y < height; ++y)
    convolve_row(in, out, width, height, weights, ksize, y);
```

OpenMP creates a team of threads and divides the rows between them. Each thread runs `convolve_row` for its own rows. At the end of the loop all threads wait for each other before the program continues.

### 4.1 Why this is safe

A race condition happens when two threads use the same memory and at least one of them writes to it. In our program the input image and the kernel are only read, never changed. Each row of the output is written by exactly one thread. So no two threads ever write to the same place, and we did not need any locks, critical sections, atomics or reductions.

| Data | Shared or private | Reason |
| --- | --- | --- |
| Input image and kernel | Shared | Only read |
| Output image | Shared | Each row is written by one thread only |
| Loop variable `y` | Private | OpenMP makes it private automatically |
| Variables inside `convolve_row` | Private | Each thread has its own copy on its stack |

### 4.2 Why we split by rows

We parallelised the outer loop (the rows) instead of the inner loops. This way each thread gets a large block of work and the cost of starting and sharing work is paid only once. If we had parallelised the pixel loop or the kernel loop, that cost would be paid for every row or every pixel, which would waste time.

### 4.3 Scheduling

With `schedule(static)` the rows are divided into equal blocks, one per thread, before the loop starts. Since every row takes the same amount of work, we expected this to be the best choice. Our program also supports `dynamic` and `guided` scheduling with chunks of 16 rows, and we compare all three in section 8.

Because both versions use the same `convolve_row` function and add up the numbers in the same order, the parallel output is exactly the same as the sequential output, not just close to it.

## 5. Testing correctness

We wrote 11 automated tests and all of them pass. The first group checks the filters using inputs where we already know the right answer:

| Test | Expected result |
| --- | --- |
| Kernel with 1 in the centre and 0 elsewhere | Image does not change |
| Blur of an image with one constant colour | Same colour, including the borders |
| Sharpen of a constant image | Same colour |
| Edge detection of a constant image | Completely black |
| Kernel that is not symmetric | Image moves by one pixel in the expected direction |
| Blur of a single bright pixel | The blur kernel itself appears in the output |
| Saving and loading a BMP file | Same image as before |

The second group compares the parallel output with the sequential output for all three filters, all three schedules, and 1, 2, 3, 4, 7, 8 and 16 threads. Some of these thread counts do not divide the number of rows evenly, and 16 is more than our machine has. We also tested an image with only 3 rows and 8 threads, so some threads get no work at all. The benchmark program also checks the output on every run.

## 6. Experimental setup

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 5 3500U, 4 physical cores, 8 threads |
| Operating system | Windows 11 Pro |
| Compiler | Microsoft Visual C++ 14.50, Release build, OpenMP 2.0 |
| Image sizes | 2000x1500 (3 MP), 4000x3000 (12 MP), 8000x6000 (48 MP) |
| Filters | Edge detection 3x3, Gaussian blur 5x5, sharpening 3x3 |
| Threads | 1, 2, 4, 8 |
| Timer | `omp_get_wtime()`, measuring only the filter |

We used these formulas, where T_seq is the sequential time and T_p is the time with p threads:

> Speedup S(p) = T_seq / T_p
>
> Efficiency E(p) = S(p) / p

Each test was run 5 times and we kept the fastest run. Other programs on the laptop can only slow a run down, never speed it up, so the fastest run is the most reliable one.

The runs were also interleaved. In each round we ran the sequential version once and then each thread count once, and then started the next round. We added this after our first attempt, when the sequential time for the same image changed by about 30% between runs. A laptop CPU slows down as it heats up, and if all the sequential runs were done first and all the 8-thread runs last, this would affect the speedup numbers.

## 7. Results

### 7.1 Execution time

Execution time in seconds for the 48 MP image:

| Filter | Sequential | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | --- | --- | --- | --- | --- |
| Edge detection 3x3 | 2.48 | 2.65 | 1.62 | 0.98 | 0.66 |
| Gaussian blur 5x5 | 5.85 | 5.97 | 3.79 | 2.27 | 1.51 |
| Sharpening 3x3 | 2.38 | 2.07 | 1.43 | 0.92 | 0.67 |

![Execution time against number of threads](plots/execution_time.png)

The blur took the longest because its kernel is 5x5. With 1 thread the OpenMP version took about the same time as the sequential version, which shows that OpenMP itself adds almost no extra cost here.

### 7.2 Speedup

Speedup for the 48 MP image:

| Filter | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | --- | --- | --- | --- |
| Edge detection 3x3 | 0.94 | 1.53 | 2.54 | 3.75 |
| Gaussian blur 5x5 | 0.98 | 1.54 | 2.57 | 3.86 |
| Sharpening 3x3 | 1.15 | 1.66 | 2.57 | 3.56 |

![Speedup against number of threads](plots/speedup.png)

All three filters gave almost the same speedup. The curves stay below the ideal line, and the gap gets bigger after 4 threads, which is the number of physical cores in our CPU.

### 7.3 Efficiency

Parallel efficiency for the 48 MP image:

| Filter | 1 thread | 2 threads | 4 threads | 8 threads |
| --- | --- | --- | --- | --- |
| Edge detection 3x3 | 94% | 77% | 63% | 47% |
| Gaussian blur 5x5 | 98% | 77% | 64% | 48% |
| Sharpening 3x3 | 115% | 83% | 64% | 44% |

![Parallel efficiency against number of threads](plots/efficiency.png)

Efficiency goes down as threads are added, so each new thread helps less than the one before. The 1-thread values are not exactly 100% only because of small timing differences between runs.

### 7.4 Effect of image size

Speedup with 8 threads for each image size:

| Filter | 3 MP | 12 MP | 48 MP |
| --- | --- | --- | --- |
| Edge detection 3x3 | 3.19 | 3.45 | 3.75 |
| Gaussian blur 5x5 | 3.34 | 3.47 | 3.86 |
| Sharpening 3x3 | 2.80 | 3.64 | 3.56 |

![Speedup for different image sizes](plots/scalability.png)

For edge detection and blur, bigger images gave slightly better speedup, because there is more work to share. Sharpening did not follow this pattern. The 3 MP image finishes in well under half a second, so small differences there can come from timing noise.

## 8. Comparing schedules

Time in milliseconds with 8 threads on the 48 MP image (best of 5 runs):

| Filter | Sequential | static | dynamic (16 rows) | guided (16 rows) |
| --- | --- | --- | --- | --- |
| Edge detection 3x3 | 2924 | 567 | 512 | 578 |
| Gaussian blur 5x5 | 5437 | 1446 | 1289 | 1271 |
| Sharpening 3x3 | 1999 | 667 | 598 | 590 |

We expected static scheduling to be the fastest, but with 8 threads dynamic was about 10% faster for all three filters, and guided was faster for two of them. With 1, 2 and 4 threads the difference between schedules was too small to matter.

Our explanation is that with 8 threads, two threads share each physical core and the laptop was also running other programs, so the threads do not all run at the same speed. With static scheduling a slow thread still has to finish its whole block while the others wait. With dynamic scheduling the faster threads simply take more rows. We did not test this idea separately.

These numbers come from a separate run from section 7, and the absolute speedups in that run were higher (for example 5.15 instead of 3.75 for edge detection with static scheduling). So only the comparison between the schedules in this table should be used, not the exact numbers.

## 9. Discussion

The speedup we got is below the ideal value. This is not because of the algorithm, since almost all of the work can run in parallel. Amdahl's law says that if a fraction f of the work is sequential, the speedup with p threads is at most:

> S(p) ≤ 1 / ( f + (1 − f) / p )

The only sequential part in our timed code is creating the empty output image, which is a few percent at most. With f = 0.03, the limit for 4 threads would be about 3.7, but we measured about 2.5. So the rest of the gap must come from the hardware. We think there are three main reasons, although we did not measure them separately:

1. Our CPU has 4 physical cores but 8 threads. Threads 5 to 8 share cores with threads 1 to 4, so going from 4 to 8 threads only gave about 1.4 to 1.5 times more speed instead of 2 times.
2. A laptop CPU runs faster when only one core is busy and slows its clock down when all cores are busy. This helps the sequential version and lowers our speedup even at 2 and 4 threads.
3. All threads share the same memory. A 48 MP image is 144 MB, and the output is another 144 MB, so the memory bandwidth limits how fast the threads can read and write.

Limitations of our work:

- All measurements were done on one laptop that was being used at the same time. The 1-thread OpenMP time, which should equal the sequential time, was between 0.94 and 1.15 of it for the two larger images and between 0.84 and 1.45 for the 3 MP image.
- Speedups changed between different measurement sessions on the same machine, so numbers should only be compared within the same run.
- We only support BMP images and used generated test images. The content of an image does not change how long convolution takes, so this does not affect the timings.

## 10. Conclusion

By adding one OpenMP directive to the row loop, we made image convolution 3.6 to 3.9 times faster on a 4-core, 8-thread laptop, and the output stayed exactly the same as the sequential version. Convolution was a good fit for OpenMP because every output pixel can be calculated independently, so we did not need any synchronisation. Efficiency fell from about 80% with 2 threads to under 50% with 8 threads, which shows that the hardware, not the algorithm, was the limit.

If we had more time, we would:

- run the tests on a desktop or server CPU with more physical cores;
- also parallelise the creation of the output image;
- use a separable Gaussian blur, which needs 10 multiplications per pixel instead of 25;
- try SIMD instructions inside each row together with threading;
- process a batch of images with one image per thread and compare it with our row-based approach.

## Appendix: how to build and run

The project needs CMake and a C++17 compiler with OpenMP (we used Visual Studio).

```bash
cmake -S . -B build
cmake --build build --config Release

./build/Release/test_convolve.exe
./build/Release/convolve.exe --generate 8000x6000 --filter blur \
    --threads 8 --compare
./build/Release/benchmark.exe --repeats 5
python plot_results.py --physical-cores 4
```

| File | Contents |
| --- | --- |
| `src/convolve.cpp`, `src/convolve.hpp` | The three filters and the sequential and OpenMP versions |
| `src/image.cpp`, `src/image.hpp` | Image storage, BMP files and the test image generator |
| `src/main.cpp` | Program for filtering one image and comparing the two versions |
| `src/benchmark.cpp` | Runs all the timing tests and saves them to a CSV file |
| `tests/test_convolve.cpp` | Correctness tests |
| `plot_results.py` | Draws the graphs from the CSV file |
