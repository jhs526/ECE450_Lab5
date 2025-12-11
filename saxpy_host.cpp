#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <fstream>

std::string loadKernel(const char* filename) {
    std::ifstream file(filename);
    return std::string(std::istreambuf_iterator<char>(file),
                       std::istreambuf_iterator<char>());
}

int main() {
	// Define n and a
    const int n = 1024;
    float a = 2.5f;

    // Define x and y as vectors
    std::vector<float> x(n), y(n);

    for (int i = 0; i < n; i++) {
        x[i] = (float)i;
        y[i] = (float)(2*i);
    }

    // Select platform and device
    cl_platform_id platform;
    cl_device_id device;
    clGetPlatformIDs(1, &platform, NULL);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ACCELERATOR, 1, &device, NULL);

    cl_int err;

    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);

    // Create buffers
    cl_mem x_buf = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  sizeof(float) * n, x.data(), &err);

    cl_mem y_buf = clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                  sizeof(float) * n, y.data(), &err);

    // Build the program
    std::string source = loadKernel("saxpy.cl");
    const char* src = source.c_str();

    cl_program program = clCreateProgramWithSource(context, 1, &src, NULL, &err);
    clBuildProgram(program, 1, &device, NULL, NULL, NULL);

    cl_kernel kernel = clCreateKernel(program, "saxpy", &err);

    // Set kernel args
    clSetKernelArg(kernel, 0, sizeof(float), &a);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &x_buf);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &y_buf);
    clSetKernelArg(kernel, 3, sizeof(int), &n);

    // Run kernel
    size_t globalSize = n;
    clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &globalSize, NULL, 0, NULL, NULL);

    //Read from output buffer
    clEnqueueReadBuffer(queue, y_buf, CL_TRUE, 0, sizeof(float) * n, y.data(), 0, NULL, NULL);

    // Print sample output
    std::cout << "y[10] = " << y[10] << std::endl;

    return 0;
}
