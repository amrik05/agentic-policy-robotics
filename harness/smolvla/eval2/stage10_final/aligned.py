"""Optional horizontal visual servo. The model controls z, rotation and fingers."""
import numpy as np
class Aligned:
    def __init__(self,client,cap):
        self.client=client
        self.cap=cap
        self.count=0
    def predict(self,obs,options=None):
        a=self.client.predict(obs,options=options).copy()
        p=obs['states'][:3]
        xy=(self.cap[:2]-p[:2])/.05
        self.count+=1
        native_xy = a[:, :2].copy()
        guided_xy = np.clip(xy, -.22, .22)
        a[:, :2] = 0.5 * native_xy + 0.5 * guided_xy
        print('ALIGN',self.count,np.round(p,3),np.round(a[:,2].mean(),3),np.round(a[:,6].mean(),2))
        return a
