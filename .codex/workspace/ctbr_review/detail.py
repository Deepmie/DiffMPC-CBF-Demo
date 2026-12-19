from stats import *
for f in sys.argv[1:]:
 d=load(f)
 print(f,d['info'][-1],Counter(d['status']))
 for i in list(range(58,110,8))+list(range(109,len(d['t']),2))+[len(d['t'])-1]:
  if i>=len(d['t']):continue
  x,y,psi,v=d['state'][i]
  pos=(d['ob'][i,0]-[x,y])@np.array([[np.cos(psi),-np.sin(psi)],[np.sin(psi),np.cos(psi)]])
  print(i+1,d['status'][i],'v,u',np.round([v,*d['u'][i]],2),'obs',pos.round(2).ravel(),'h0',d['h'][i,0,:3].round(2),'min',d['h'][i,:,:3].min(0).round(2),'s',d['slack'][i,:,:3].max(0).round(3))
