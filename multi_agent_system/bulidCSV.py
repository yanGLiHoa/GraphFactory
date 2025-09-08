import csv
data =[
    ['source','target'],
    [0,1],
    [0,3],
    [1,2],
    [1,3],
    [2,3],
    [2,4],
    [4,3],
    [4,0],
]

with open('edge.csv','w',newline='',encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerows(data)