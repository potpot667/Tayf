import time
from tayf.ml import dataset_lab as dl
if __name__=='__main__':
    t=time.time(); d=dl.captures(50); d.to_csv('data/ml/dataset_design/lab_windows.csv',index=False); print(time.time()-t)
    c=d.drop_duplicates('cap'); print(c.groupby('label')[['found','make_s','process_s']].mean().round(2)); print(d.groupby('label').size())
