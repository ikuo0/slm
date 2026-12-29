import numpy as np
h=np.load('SR1100/hdc.npy',mmap_mode='r')
p=np.lib.format.open_memmap('SR1100/packed.npy','w+',dtype='uint8',shape=(len(h),2000))
for i in range(0,len(h),4096):
 a=(h[i:i+4096]+1).astype('uint8')
 p[i:i+4096]=a[:,::4]|(a[:,1::4]<<2)|(a[:,2::4]<<4)|(a[:,3::4]<<6)
p.flush()
