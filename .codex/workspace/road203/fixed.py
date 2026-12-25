from compare import read, np, save, road, lateral, cases, psi

def predict(r,beta_gain,yaw_scale):
    x,y,h,v=r['x']
    a,steer=r['z'][0][4:6]
    b=np.arctan((1.4166/2.46894)*np.tan(steer))
    return np.array([x+.1*v*np.cos(h+beta_gain*b),y+.1*v*np.sin(h+beta_gain*b),h+.1*v*.55*yaw_scale*np.sin(b)/1.4166,v+.1*a])

def main():
    stats=[]
    for tag in ('base','cold','s202','s204'):
        seq=read(cases[tag])
        for gain,ys in [(1.,1.),(.34,1.),(.34,.55)]:
            rows=[]
            for r in seq:
                if not r['valid']:continue
                p=predict(r,gain,ys)
                if gain==1.:
                    np.testing.assert_allclose(p,r['z'][1][:4],atol=1e-5,rtol=0)
                a=r['actual']
                diff=p[2]-a[2]
                true=road(r,a,.0375)
                hat=road(r,p,.0375)
                j=true.argmin()
                g=np.array(r['g'])[0,3:,0]
                threshold=(1-g)*np.array(r['b'])[0,3:]
                rows.append(dict(k=r['k'],steer=r['z'][0][5],lat=abs(lateral(r,p)-lateral(r,a)),yaw=abs(np.arctan2(np.sin(diff),np.cos(diff))),
                             hp=hat[j],ha=true[j],h_over=hat[j]-true[j],psi_p=(hat-threshold)[j],psi_a=(true-threshold)[j]))
            if tag=='base' and gain==1.:
                save('psi_base',rows)
            stats.append(dict(tag=tag,beta_gain=gain,yaw_scale=ys,n=len(rows),
               lat_mae=np.mean([row['lat'] for row in rows]),yaw_mae=np.mean([row['yaw'] for row in rows]),
               h_mae=np.mean([abs(row['h_over']) for row in rows]),
               h_over_p95=np.quantile([row['h_over'] for row in rows],.95)))
    save('fixed',stats)
if __name__=='__main__':main()
