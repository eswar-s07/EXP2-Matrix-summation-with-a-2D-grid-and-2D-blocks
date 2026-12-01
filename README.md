# PCA-EXP-2-Matrix-Summation-using-2D-Grids-and-2D-Blocks-AY-23-24

<h3>AIM:</h3>
<h3>ENTER YOUR NAME : Eswar S</h3>
<h3>ENTER YOUR REGISTER NO : 212225230067</h3>
<h3>EX. NO</h3>
<h3>DATE : 18/11/2026</h3>
<h1> <align=center> MATRIX SUMMATION WITH A 2D GRID AND 2D BLOCKS </h3>
i.  Use the file sumMatrixOnGPU-2D-grid-2D-block.cu
ii. Matrix summation with a 2D grid and 2D blocks. Adapt it to integer matrix addition. Find the best execution configuration. </h3>

## AIM:
To perform  matrix summation with a 2D grid and 2D blocks and adapting it to integer matrix addition.

## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler




## PROCEDURE:

1.	Initialize the data: Generate random data for two input arrays using the initialData function.
2.	Perform the sum on the host: Use the sumMatrixOnHost function to calculate the sum of the two input arrays on the host (CPU) for later verification of the GPU results.
3.	Allocate memory on the device: Allocate memory on the GPU for the two input arrays and the output array using cudaMalloc.
4.	Transfer data from the host to the device: Copy the input arrays from the host to the device using cudaMemcpy.
5.	Set up the execution configuration: Define the size of the grid and blocks. Each block contains multiple threads, and the grid contains multiple blocks. The total number of threads is equal to the size of the grid times the size of the block.
6.	Perform the sum on the device: Launch the sumMatrixOnGPU2D kernel on the GPU. This kernel function calculates the sum of the two input arrays on the device (GPU).
7.	Synchronize the device: Use cudaDeviceSynchronize to ensure that the device has finished all tasks before proceeding.
8.	Transfer data from the device to the host: Copy the output array from the device back to the host using cudaMemcpy.
9.	Check the results: Use the checkResult function to verify that the output array calculated on the GPU matches the output array calculated on the host.
10.	Free the device memory: Deallocate the memory that was previously allocated on the GPU using cudaFree.
11.	Free the host memory: Deallocate the memory that was previously allocated on the host.
12.	Reset the device: Reset the device using cudaDeviceReset to ensure that all resources are cleaned up before the program exits.

## PROGRAM:
```
%%writefile matrix_sum.cu


#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <sys/time.h>

#define N 1024

#define CHECK(call) \
{ \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        printf("CUDA Error: %s\n", cudaGetErrorString(err)); \
        exit(1); \
    } \
}

double seconds()
{
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return tp.tv_sec + tp.tv_usec * 1.e-6;
}

// Initialize matrix with random integers
void initialData(int *A, int size)
{
    for(int i = 0; i < size; i++)
        A[i] = rand() % 100;
}

// Matrix addition on CPU
void sumMatrixOnHost(int *A, int *B, int *C, int nx, int ny)
{
    for(int iy = 0; iy < ny; iy++)
    {
        for(int ix = 0; ix < nx; ix++)
        {
            int index = iy * nx + ix;
            C[index] = A[index] + B[index];
        }
    }
}

// Matrix addition on GPU using 2D grid and 2D blocks
__global__ void sumMatrixOnGPU2D(int *A, int *B, int *C, int nx, int ny)
{
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;

    unsigned int index = iy * nx + ix;

    if(ix < nx && iy < ny)
        C[index] = A[index] + B[index];
}

// Compare CPU and GPU results
void checkResult(int *hostRef, int *gpuRef, int size)
{
    for(int i = 0; i < size; i++)
    {
        if(hostRef[i] != gpuRef[i])
        {
            printf("Results do not match!\n");
            return;
        }
    }

    printf("Arrays match successfully!\n");
}

int main()
{
    int nx = N;
    int ny = N;
    int nxy = nx * ny;
    size_t nBytes = nxy * sizeof(int);

    int *h_A = (int *)malloc(nBytes);
    int *h_B = (int *)malloc(nBytes);
    int *hostRef = (int *)malloc(nBytes);
    int *gpuRef = (int *)malloc(nBytes);

    srand(123);

    initialData(h_A, nxy);
    initialData(h_B, nxy);

    // CPU matrix addition
    double iStart = seconds();

    sumMatrixOnHost(h_A, h_B, hostRef, nx, ny);

    double cpuTime = seconds() - iStart;

    // Allocate GPU memory
    int *d_A, *d_B, *d_C;

    CHECK(cudaMalloc((void **)&d_A, nBytes));
    CHECK(cudaMalloc((void **)&d_B, nBytes));
    CHECK(cudaMalloc((void **)&d_C, nBytes));

    // Copy input matrices to GPU
    CHECK(cudaMemcpy(d_A, h_A, nBytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B, nBytes, cudaMemcpyHostToDevice));

    // Configure 2D grid and 2D block
    dim3 block(16, 16);
    dim3 grid((nx + block.x - 1) / block.x,
              (ny + block.y - 1) / block.y);

    printf("Grid dimensions: (%d, %d)\n", grid.x, grid.y);
    printf("Block dimensions: (%d, %d)\n", block.x, block.y);

    // Execute GPU kernel
    iStart = seconds();

    sumMatrixOnGPU2D<<<grid, block>>>(d_A, d_B, d_C, nx, ny);

    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    double gpuTime = seconds() - iStart;

    // Copy result from GPU to CPU
    CHECK(cudaMemcpy(gpuRef, d_C, nBytes, cudaMemcpyDeviceToHost));

    // Verify results
    checkResult(hostRef, gpuRef, nxy);

    // Display sample matrices
    printf("\nMatrix A (first 4 elements): ");
    for(int i = 0; i < 4; i++)
        printf("%d ", h_A[i]);

    printf("\nMatrix B (first 4 elements): ");
    for(int i = 0; i < 4; i++)
        printf("%d ", h_B[i]);

    printf("\nMatrix C (first 4 elements): ");
    for(int i = 0; i < 4; i++)
        printf("%d ", gpuRef[i]);

    printf("\n\nCPU Execution Time: %f seconds\n", cpuTime);
    printf("GPU Execution Time: %f seconds\n", gpuTime);

    // Free GPU memory
    CHECK(cudaFree(d_A));
    CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_C));

    // Free CPU memory
    free(h_A);
    free(h_B);
    free(hostRef);
    free(gpuRef);

    CHECK(cudaDeviceReset());

    return 0;
}

```

## OUTPUT:
![alt text](image.png)

## RESULT:
The host took 0.008520 seconds to complete it’s computation, while the GPU outperforms the host and completes the computation in 0.000640 seconds. Therefore, float variables in the GPU will result in the best possible result. Thus, matrix summation using 2D grids and 2D blocks has been performed successfully.