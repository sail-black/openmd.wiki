# Welcome to the HPC-Wiki

This Wiki here started during the Nvidia Hackthon in collaboration with HZB in March 2022. 

## CUDA concepts 
### PyCuda

To program a python function with CUDA, we can use pycUDA to define kernels in a C-wise manner. For example, we can define scalar multiplication of a vector via

```python
import pycuda.autoinit
import pycuda.driver as drv
import numpy as np
from pycuda import gpuarray
from pycuda.compiler import SourceModule

ker = SourceModule("""
__global__ void scalar_multiply_kernel(float *outvec, float scalar, float *vec)
{
 int i = threadIdx.x;
 outvec[i] = scalar*vec[i];
}
""")
scalar_multiply_gpu = ker.get_function("scalar_multiply_kernel")

testvec = np.random.randn(512).astype(np.float32)
testvec_gpu = gpuarray.to_gpu(testvec)
outvec_gpu = gpuarray.empty_like(testvec_gpu)

scalar_multiply_gpu( outvec_gpu, np.float32(2), testvec_gpu, block=(512,1,1), grid=(1,1,1))

print( "Does our kernel work correctly? : {}".format(np.allclose(outvec_gpu.get() , 2*testvec) ))
```
### cuNumerics

## Talking to a supercomputer 
### SLURM 

To talk to a supercomputer we use SLURM. For a test please run the following on your slurm systems
```bash 
srun -N 1 --ntasks=4 --mem=10G -p all-gpu --gres=gpu:1 --time=24:00:00 --pty bash
```  
