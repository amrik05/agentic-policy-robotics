import os
CASES=[('swap',4,'ketchup'),('task',3,'ketchup'),('swap',7,'milk'),('task',4,'milk'),('swap',0,'alphabet soup'),('task',1,'alphabet soup')]
i=int(os.environ['SLURM_ARRAY_TASK_ID'])
variant,task,target=CASES[i]
suite='libero_object_'+variant
seed=0
visual={'ketchup':'ketchup bottle','milk':'milk carton','alphabet soup':'alphabet soup can'}[target]
