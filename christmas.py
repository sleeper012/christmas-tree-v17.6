"""实时粒子圣诞夜。安装 requirements.txt 后运行 python christmas.py。
鼠标轻扫拨雪，拖动旋转，单击或 Z 散开与聚合，B 切换丝带，D 切换装饰，S 切换落雪，Space 暂停，左右键跳过一幕，R 重播，F 显示帧率，Esc 退出。
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pygame as pg

# ── CONFIG 常量 ───────────────────────────────────────────────────────────
CONFIG = dict(width=960, height=540, fps=60, cycle=30., tree=2050, ribbon=8750, silk=3300,
              ornaments=(.064,.119,.176,.229,.289,.342,.403,.468,.521,.578,.649,.714,.775,.843),
              snow=640, snow_speed=.56, seed=1225, trail=172, bloom=5)
W, H = CONFIG['width'], CONFIG['height']
GOLD, MILK, RED, PINE, ROSE = range(5)
PALETTE = np.array([(249,193,128),(255,243,232),(194,70,68),(84,137,115),
                    (229,169,211)],dtype=float)
TAU = math.tau
rng = np.random.default_rng(CONFIG['seed'])
sin, cos = np.sin, np.cos


# ── 粒子类，按列保存粒子属性，整批向量化积分 ──────────────────────────────
class Particles:
    def __init__(self, n):
        self.position = np.zeros((n,2),float)
        self.velocity = np.zeros_like(self.position)
        self.drag = rng.uniform(12,17,n)[:,None]
        self.turbulence = 170
        self.life = rng.random(n)
        self.duration = rng.uniform(2.3,7,n)
        self.size = rng.choice(3,n,p=[.80,.19,.01])
        self.color = np.zeros((n,3))
        self.alpha = np.zeros(n)
        self.phase = rng.uniform(0,TAU,n)
        self.age = 0.

    def integrate(self, targets, rgb, strength, dt, t):
        self.life = (self.life + dt/self.duration) % 1.
        p = self.phase
        noise = np.column_stack((sin(2.4*t+p)+.55*sin(4.8*t+3*p),
                                 cos(1.8*t+p)+.4*sin(5.1*t-p)))
        if not self.age:
            self.position[:] = targets
            self.color[:] = rgb
        self.age += dt
        self.velocity += (210*(targets-self.position) + self.turbulence*noise)*dt
        self.velocity *= np.exp(-self.drag*dt)
        self.position += self.velocity*dt
        self.color += (rgb-self.color)*min(1.,dt*7)
        self.alpha[:] = strength*sin(np.pi*self.life)


# ── 发射器：树身、绕树光带、雪花与星尘 ───────────────────────────────
def smooth(a,b,x):
    u = np.clip((x-a)/(b-a),0.,1.)
    return u*u*(3-2*u)


class Emitter:
    def __init__(self):
        n = CONFIG['tree']
        self.h = rng.random(n)
        self.radius = (1-self.h)**.88*np.sqrt(rng.random(n))*107
        self.theta = rng.random(n)*TAU
        self.green = rng.choice([GOLD,PINE,MILK,ROSE],n,p=[.43,.22,.13,.22])
        self.u = rng.random(CONFIG['ribbon'])
        self.spread = rng.normal(0,1,(len(self.u),2))
        self.stars = rng.uniform([0,0],[W,H],(CONFIG['snow'],2))
        self.fall = rng.random(len(self.u))
        self.pools = {}
        self.drift = rng.random((3,3600))
        self.spin = self.scatter = 0.
        self.expand = False
        self.snow_on = True
        self.wind = np.zeros_like(self.stars)
        self.gust = np.zeros_like(self.stars)
        self.mouse = None
        self.silk_on = True
        self.decor_on = True
        self.decor_points = self.make_decor()
        # 金边和中间的散点各自采样，翻转时仍能看出宽窄变化。
        self.along, side, self.glint = rng.random((3,CONFIG['silk']))
        self.hem = rng.random(len(side))<.35
        self.side = np.where(self.hem,np.sign(side-.5)*(.97+.06*side),side*2-1)

    def emit(self, key, xy, color, power, spread=0):
        if key not in self.pools:
            pool = self.pools[key] = Particles(len(xy))
            pool.ray = np.column_stack([cos(pool.phase),sin(pool.phase)])*rng.uniform(25,380,len(xy))[:,None]
            if key=='decor':
                pool.size.fill(0)
                pool.turbulence = 24
                pool.drag.fill(15)
        pool = self.pools[key]
        rgb = PALETTE[color]
        if self.end and key!='snow':
            xy = xy*(1-self.end)+self.end*np.array([480,270])+pool.ray*self.burst
            rgb = rgb*(1-self.end)+PALETTE[MILK]*self.end
            power = power*(1-smooth(28.75,29.92,self.t))
        if key!='snow':
            spread+=self.scatter*.92
        if spread:
            xy = xy+pool.ray*spread
        pool.integrate(xy,rgb,power,self.dt,self.t)
        self.active.append(pool)

    def tree(self):
        t,turn = self.t,self.time*.31+self.spin
        h,r = self.h,self.radius
        a = self.theta+turn
        xy = np.column_stack([480+r*cos(a),398-280*h+sin(a)*r*.23])
        explode = smooth(0,1.15,t)*(1-smooth(1.35,4,t))
        xy = np.array([480,270])+(xy-[480,270])*smooth(0,1.3,t)
        grow = smooth(3.7,4.5,t-7.45*h)
        light = .12+.81*grow if t>=4 else np.full(len(h),.68)
        tint = np.where((self.green==PINE)&(sin(a+t*.32)>.1),RED,self.green)
        self.emit('tree',xy,tint,light*(.32+.19*sin(a)),explode*.55)
        # 12–20 秒，光带舒展，20–27 秒，一道细光沿曲线升到树顶。
        u = (self.u+self.time*.021)%1
        a = u*TAU*4.55+turn
        breath = 1+.075*sin(1.1*(t-12))*smooth(12,14,t)*(1-smooth(18,20,t))
        r = (1-u)**.84*108*breath
        q = np.column_stack((480+r*cos(a),388-272*u+r*.25*sin(a)))
        width=(1.9+13*self.fall**1.75)*(1-.64*u)
        q += self.spread*width[:,None]
        front=smooth(3.7,4.55,t-7.45*u)
        f = (.35+.65*front)*(.49+.46*np.exp(-((u-(t-20)/6)/.06)**2))
        self.emit('ribbon',q,np.where(self.u>.70,MILK,ROSE),
                  f*(1+.46*sin(a))*(1-.64*u)*smooth(1,3.9,t),explode*.45)

        if self.decor_on:
            self.decor(turn)
        if self.silk_on:
            self.silk(turn,explode)
        # 树心的星尘沿径向逐渐淡出
        level,theta,seed=self.drift
        age=(seed+self.time*.088)%1
        angle=theta*TAU+turn+.35*sin(age*3+theta*8)
        dist=(12+176*age)*(1-.85*level)
        dust=np.column_stack((480+dist*cos(angle),393-276*level+.19*dist*sin(angle)))
        alpha=.34*smooth(0,.18,age)*(1-smooth(.28,1,age))*smooth(1,4,t)
        self.emit('drift',dust,np.where(seed<.5,ROSE,GOLD),alpha,explode*.5)

    @staticmethod
    def make_decor():
        points = []
        for i,u in enumerate(CONFIG['ornaments']):
            flake = i in (1,3,4,6,9,11,12)
            size = (10.5 if flake else 7.5)*(1-.34*u)
            def dot(x,y,b=1):
                points.append((u,x*size,y*size-14*(1-.34*u),MILK if flake else GOLD,b))
            for y in np.linspace(1,1.9,7):
                dot(0,y,.48)
            if flake:
                for a in np.arange(6)*TAU/6+.18:
                    x,y=sin(a),cos(a)
                    for j in np.linspace(.08,1,10):
                        dot(x*j,y*j)
                    for sign in [-1,1]:
                        for j in np.linspace(.05,.26,4):
                            dot((.5+j)*x+sign*j*y,(.5+j)*y-sign*j*x)
            else:
                for a in np.arange(44)*TAU/44:
                    dot(cos(a),sin(a))
                    dot(cos(a),.18*sin(a),.52)
                dot(-.35,.47,1.8)
        return np.array(points).T

    def decor(self,turn):
        u,x,y,color,b=self.decor_points
        a=28.6*u+turn
        r=114*(1-u)**.82
        tilt=.105*sin(self.time*1.7+u*70)
        xy=np.column_stack((480+r*cos(a)+x*cos(tilt)-y*sin(tilt),
                            388-272*u+.25*r*sin(a)-x*sin(tilt)-y*cos(tilt)))
        glow=.58+.37*np.maximum(0,cos(self.time*2.1+u*80))**16
        power=b*glow*smooth(-.42,.36,sin(a))*smooth(3.5,5.1,self.t-u*5)
        self.emit('decor',xy,color.astype(int),power*(1-smooth(.03,.6,self.scatter)))

    def silk(self, turn, explode):
        u,t = self.along,self.time
        a=1.32-u*16.65+.16*sin(u*14+t*.63)+turn
        twist=u*20.8+.56*sin(t*.92+u*10)+t*.38
        width=(9.2-5.4*u)*self.side
        r=126*(1-u)**.83+width*sin(twist)
        xy=np.column_stack((480+r*cos(a),388-270*u+.23*r*sin(a)-width*cos(twist)))
        gleam=np.maximum(0,cos(16*u-t*2.25))**12
        power=(.23+.27*self.hem+.34*self.glint**8)*(.84+.62*gleam)
        power*= (.35+.65*smooth(-.8,.65,sin(a)))*(1-.55*u)
        power*=smooth(2.2,4.1,self.t-2.5*u)*smooth(0,.042,u)*(1-smooth(.88,.99,u))
        self.emit('silk',xy,np.where(self.glint>.92,MILK,GOLD),
                  power*(1-.57*self.scatter),explode*.4)

    # ── 30 秒时间轴 ─────────────────────────────────────────────────────
    def timeline(self, elapsed, dt):
        self.time,self.dt = elapsed,dt
        self.t = t = elapsed%CONFIG['cycle']
        self.scatter+=(float(self.expand)-self.scatter)*(1-math.exp(-4*dt))
        self.active = []
        self.end = smooth(27,28.45,t)
        self.burst = smooth(28.45,29.9,t)
        self.tree()
        if self.snow_on:
            self.snow()
        return self.active

    def sweep(self,pos):
        previous=self.mouse
        self.mouse=(*pos,self.time)
        if not previous or not self.snow_on or 'snow' not in self.pools:
            return
        dx,dy=pos[0]-previous[0],pos[1]-previous[1]
        distance=math.hypot(dx,dy)
        dt=self.time-previous[2]
        if dt>.2 or distance<max(1,dt*200):
            return
        direction=np.array([dx,dy])/distance
        delta=self.pools['snow'].position-previous[:2]
        delta-=np.clip(delta@direction,0,distance)[:,None]*direction
        radius=np.linalg.norm(delta,axis=1)
        strength=(1-smooth(15,185,radius))*min(distance*2.2,470)
        self.gust+=strength[:,None]*(.48*direction+delta/(radius[:,None]+9)+[0,-.17])
        np.clip(self.gust,-640,640,out=self.gust)

    def snow(self):
        elapsed=self.time*CONFIG['snow_speed']
        x,y = self.stars.T
        depth=(np.arange(len(x))*11+13)%16/16
        sway=(3+depth*12)*(sin(.51*elapsed+x)+.45*sin(.24*elapsed+y)+.7*sin(.29*elapsed))
        px=x+sway
        py=(y+elapsed*(10+depth*28+4*sin(x)))%(H+40)-20
        # 临界阻尼使光点在约三秒内自然回落。
        self.gust-=self.dt*(6*self.gust+9*self.wind)
        self.wind+=self.dt*self.gust
        px+=self.wind[:,0]
        py+=self.wind[:,1]
        rush=np.minimum(1,np.linalg.norm(self.wind,axis=1)/64)
        power=(.35+.44*depth+.78*rush)*(.23+.77*smooth(54,192,abs(px-W/2)))*(1+.28*self.end)
        # 远景光点越过下边缘后直接回到上方，避免积分时划过全屏。
        xy=np.column_stack((px,py))
        if 'snow' in self.pools:
            pool=self.pools['snow']
            reset=abs(pool.position[:,1]-py)>H/2
            pool.position[reset]=xy[reset]
            pool.velocity[reset]=0
        self.emit('snow',xy,MILK,power)
        self.pools['snow'].size[:]=(depth+.28*rush>.71).astype(int)


# ── 绘制光效：缓存发光贴片，批量相加，低分辨率光晕 ─────────────────────
def lights():
    bank=[]
    for col in PALETTE:
        for size in range(3):
            for level in range(8):
                radius=(3,5,9)[size]
                grid=np.arange(-radius,radius+1)
                d=grid[:,None]**2+grid[None,:]**2
                halo=np.exp(-3.7*d/radius**2)*.16
                core=np.exp(-d/(.56+.6*size))
                lum=(level/7)*(halo+core)
                bank.append(pg.surfarray.make_surface(np.minimum(255,lum[:,:,None]*col).astype('uint8')).convert())
    return bank


class Glow:
    def __init__(self,screen):
        self.screen=screen
        self.canvas=screen.copy()
        self.fade=screen.copy()
        self.fade.fill('black')
        self.fade.set_alpha(CONFIG['trail'])
        self.low=pg.Surface((W//CONFIG['bloom'],H//CONFIG['bloom'])).convert()
        self.soft=screen.copy()
        self.bank=lights()
        self.sky=screen.copy()
        self.sky.fill((0,0,1))
        self.title=None
        script=Path('/System/Library/Fonts/Supplemental/SnellRoundhand.ttc')
        if script.exists():
            pg.font.init()
            self.title=pg.font.Font(str(script),31).render('Merry Christmas',True,(237,220,218))
        for j in range(16500):
            x,y=rng.uniform([0,0],[W,H]) if j<1740 else rng.normal([480,411],[139,37])
            self.sky.set_at((int(x),int(y)),tuple(rng.uniform(.012,.26)**1.24*PALETTE[rng.choice([MILK,GOLD,ROSE])]))
        self.star=pg.Surface((150,150)).convert()

        self.crown=self.make_crown()

    @staticmethod
    def make_crown():
        # 四倍采样，按五角星切面的朝向分别着色。
        size=448
        mid=size//2
        y,x=np.mgrid[-mid:mid,-mid:mid]
        r=np.hypot(x,y)
        glow=.47*np.exp(-(r/94)**2)+.33*np.exp(-(r/48)**2)
        pixels=glow[:,:,None]*[255,154,38]
        for i in range(4):
            a=i*math.pi/4
            beam=np.maximum(0,1-abs(x*cos(a)+y*sin(a))/3.3)*np.maximum(0,1-r/(210 if i%2==0 else 146))
            pixels+=beam[:,:,None]*[250,210,112]
        points=[]
        for i in range(10):
            a=i*math.pi/5-math.pi/2
            length=35 if i%2 else 79
            points.append((round(mid+length*cos(a)),round(mid+length*sin(a))))
        mask=pg.Surface((size,size))
        for i,p in enumerate(points):
            pg.draw.polygon(mask,(1+i%2,0,0),[(mid,mid),p,points[(i+1)%10]])
        faces=pg.surfarray.array3d(mask)[:,:,0].T
        for face,gold in [(1,[255,164,37]),(2,[255,235,154])]:
            use=faces==face
            f=np.clip(r[use,None]/51,0,1)**.84
            pixels[use]=(1-f)*[255,255,249]+f*gold
        result=pg.surfarray.make_surface(np.clip(pixels,0,255).astype('uint8').transpose(1,0,2)).convert()
        pg.draw.lines(result,(255,249,202),True,points,4)
        return result

    def draw_crown(self,e):
        reveal=smooth(.3,2.8,e.t)*(1-e.end)*(1-e.scatter)
        if reveal<.02:return
        pulse=math.sin(e.time*1.9)
        side=max(2,round((114+2*pulse)*reveal))
        top=pg.transform.smoothscale(self.crown,(side,side))
        top=pg.transform.rotozoom(top,2.45*math.sin(e.time*.86),1)
        self.screen.blit(top,top.get_rect(center=(480,round(96+174*e.end))),special_flags=pg.BLEND_ADD)

    def starburst(self,x,y,r,rot):
        if r<.8:
            return
        s=self.star
        s.fill('black')
        for i in range(16,0,-1):
            pg.draw.circle(s,(int(152*math.exp(-i*.39)),int(90*math.exp(-i*.44)),int(35*math.exp(-i*.46))),(75,75),int(min(74,r*i*.35)))
        for i in range(8):
            a=rot+i*np.pi/4
            pg.draw.aaline(s,(225,166,77),(75,75),(75+r*2.1*cos(a),75+r*2.1*sin(a)))
        p=[]
        for i in range(10):
            a=i*np.pi/5-np.pi*.5+.12*sin(rot*3)
            d=r*(.46 if i%2 else 1)
            p.append((75+d*cos(a),75+d*sin(a)))
        pg.draw.polygon(s,(255,243,177),p)
        self.canvas.blit(s,(x-75,y-75),special_flags=pg.BLEND_ADD)

    def draw(self,emitter):
        t=emitter.t
        self.canvas.blit(self.fade,(0,0))
        if t<27:
            self.canvas.blit(self.sky,(0,0),special_flags=pg.BLEND_ADD)
        elif t<28.45:
            fading=self.sky.copy()
            fading.fill([int(255*(1-emitter.end))]*3,special_flags=pg.BLEND_MULT)
            self.canvas.blit(fading,(0,0),special_flags=pg.BLEND_ADD)
        for p in emitter.active:
            # 离散的色阶只用于选择缓存，颜色与透明度连续积分。
            alpha=(np.minimum(1,p.alpha)*7.45).astype(int)
            use=alpha>0
            rgb=p.color[use]
            color=np.where(rgb[:,0]<115,PINE,np.where(rgb[:,1]<92,RED,
                  np.where(rgb[:,2]<165,GOLD,np.where(rgb[:,1]<206,ROSE,MILK))))
            size=p.size[use]
            idx=(color*3+size)*8+alpha[use]
            coords=(p.position[use]-(np.array([3,5,9])[size])[:,None]).round().astype(int)
            self.canvas.fblits(zip(map(self.bank.__getitem__,idx.tolist()),coords.tolist()),pg.BLEND_ADD)
        self.starburst(480,270,56*math.exp(-((t-28.52)/.21)**2),t*.9)
        pg.transform.smoothscale(self.canvas,self.low.get_size(),self.low)
        pg.transform.smoothscale(self.low,(W,H),self.soft)
        self.soft.fill((148,132,145),special_flags=pg.BLEND_MULT)
        self.screen.blit(self.canvas,(0,0))
        self.screen.blit(self.soft,(0,0),special_flags=pg.BLEND_ADD)
        self.draw_crown(emitter)
        if self.title:
            self.screen.blit(self.title,(54,47))
        if t>29.45:
            self.screen.fill([int(255*(1-smooth(29.45,30,t)))]*3,special_flags=pg.BLEND_MULT)


# ── 主循环 ───────────────────────────────────────────────────────────────
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--benchmark',action='store_true',help='不锁帧，按 60 Hz 步进一轮并报告实际吞吐量')
    cli.add_argument('--snapshots',type=Path,help='保存关键帧的目录')
    cli.add_argument('--seconds',type=float,default=0,help='指定运行时间，默认无限循环')
    args=cli.parse_args()
    pg.display.init()
    screen=pg.display.set_mode((W,H))
    pg.display.set_caption('Christmas Letter  ·  Merry Christmas')
    clock=pg.time.Clock()
    glow,emitter=Glow(screen),Emitter()
    if args.snapshots:
        args.snapshots.mkdir(exist_ok=True,parents=True)
    running,paused,stats=True,False,False
    elapsed=0.
    frame=0
    durations=[]
    anchor=None
    started=deadline=time.perf_counter()
    while running:
        start=time.perf_counter()
        for ev in pg.event.get():
            if ev.type==pg.QUIT:
                running=False
            if ev.type==pg.MOUSEBUTTONDOWN and ev.button==1:
                anchor=ev.pos
            if ev.type==pg.MOUSEMOTION and not paused and frame:
                emitter.sweep(ev.pos)
                if anchor:
                    emitter.spin+=ev.rel[0]*.012
            if ev.type==pg.MOUSEBUTTONUP and ev.button==1:
                if anchor and math.dist(anchor,ev.pos)<6: emitter.expand=not emitter.expand
                anchor=None
            if ev.type==pg.KEYDOWN:
                if ev.key==pg.K_s: emitter.snow_on=not emitter.snow_on
                if ev.key==pg.K_d: emitter.decor_on=not emitter.decor_on
                if ev.key==pg.K_b: emitter.silk_on=not emitter.silk_on
                if ev.key==pg.K_z: emitter.expand=not emitter.expand
                if ev.key==pg.K_ESCAPE: running=False
                if ev.key==pg.K_SPACE: paused=not paused
                if ev.key==pg.K_f: stats=not stats
                if ev.key==pg.K_r: elapsed=0
                if ev.key in (pg.K_RIGHT,pg.K_LEFT):
                    marks=[0,4,12,20,27,30]
                    t=elapsed%30
                    elapsed=(next(q for q in marks if q>t) if ev.key==pg.K_RIGHT
                             else next((q for q in marks[::-1] if q<t-.15),27))
        if not paused:
            dt=1/60 if args.benchmark else min(.04,max(.001,clock.get_time()/1000))
            emitter.timeline(elapsed,dt)
            glow.draw(emitter)
            pg.display.flip()
            if args.benchmark: durations.append(time.perf_counter()-start)
            if args.snapshots and frame in (75,310,650,940,1420,1680,1710,1750):
                pg.image.save(screen,args.snapshots/f'{frame}.png')
            frame+=1
            elapsed+=dt
            if stats and frame%20==0: pg.display.set_caption(f'Christmas   {clock.get_fps():.1f} FPS')
            if args.benchmark and frame>=1800 or args.seconds and elapsed>=args.seconds:
                break
            if not args.benchmark:
                deadline=max(deadline+1/CONFIG['fps'],time.perf_counter())
                remaining=deadline-time.perf_counter()
                if remaining>0: time.sleep(remaining)
                clock.tick()
        else:
            clock.tick(30)
            deadline=time.perf_counter()
    pg.quit()
    if not args.benchmark: print(f"Window average: {frame/(time.perf_counter()-started):.1f} FPS")
    if durations:
        print(f'{frame} frames, render capacity {1/np.mean(durations):.1f} FPS, p95 {np.percentile(durations,95)*1000:.2f} ms')
        if args.benchmark:
            for a,b in zip([0,4,12,20,27],[4,12,20,27,30]):
                print(f'{a:2}–{b:2}s: {1/np.mean(durations[a*60:b*60]):.1f} FPS')


if __name__=='__main__':
    main()
