"""Optional upright object guidance using RGB-D. Does not use simulator object poses."""
import numpy as np

def anchors(world,bottle,basket):
    def crop(box):
        x,y,u,v=map(round,box)
        h,w=world.shape[:2]

        x,u=np.clip([x,u],0,w)
        y,v=np.clip([y,v],0,h)

        if u<=x or v<=y:
            raise ValueError("Invalid localization box")

        return world[y:v,x:u,:3].astype(float)
    body=crop(bottle)
    high=body[:round(len(body)*.24)]
    high=high[np.isfinite(high).all(-1)]
    if len(high)<30:
        raise ValueError("Insufficient valid object depth")

    top=np.percentile(high[:,2],96)
    cap=high[np.abs(high[:,2]-top)<.003]
    if len(cap)<30 or not .045<top<.25: raise ValueError('Need an unobstructed upright object')
    xy=np.median(cap[:,:2],axis=0)
    rim=crop(basket)
    rim=rim[np.isfinite(rim).all(-1)]
    if len(rim)<30:
        raise ValueError("Insufficient valid basket depth")

    edge=rim[rim[:,2]>np.percentile(rim[:,2],75)]

    if len(edge)<10:
        raise ValueError("Insufficient basket rim points")
    center=(np.percentile(edge[:,:2],3,axis=0)+np.percentile(edge[:,:2],97,axis=0))/2
    return np.r_[xy,top],center

def plausible(gap):
    return .010 <= gap < .060

