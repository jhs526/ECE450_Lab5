// Define the SAXPY kernel
// a is const, x and y are matrices, n is vector size.

__attribute__((num_compute_units(2)))
__attribute__((xcl_simd(4)))


// Define the SAXPY kernel
// a is const, x and y are matrices, n is vector size.
__kernel void saxpy(
    const float a,
    __global const float* x,
    __global float* y,
    const int n)

{
    int i = get_global_id(0);
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

