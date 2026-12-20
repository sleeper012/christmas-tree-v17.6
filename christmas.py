"""实时粒子圣诞夜。安装 requirements.txt 后运行 python christmas.py。
拖动旋转，单击或 Z 散开与聚合，B 切换丝带，D 切换装饰，S 切换落雪，Space 暂停，左右键跳过一幕，R 重播，F 显示帧率，Esc 退出。
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import pygame as pg

# ── CONFIG 常量 ───────────────────────────────────────────────────────────
CONFIG = dict(width=960, height=540, fps=60, tree=2050, ribbon=8750, silk=3300,
              ornaments=(.064,.119,.176,.229,.289,.342,.403,.468,.521,.578,.649,.714,.775,.843),
              snow=640, snow_speed=.56, seed=1225, trail=172, bloom=5)
W, H = CONFIG['width'], CONFIG['height']
GOLD, MILK, RED, PINE, ICE = range(5)
PALETTE = np.array([(249,193,128),(255,243,232),(194,70,68),(58,213,146),
                    (172,201,255)],dtype=float)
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


def scene_phase(elapsed):
    # 入场只播放一次，成树后循环呼吸与流光。
    return elapsed if elapsed < 12 else 12 + (elapsed - 12) % 14.75


class Emitter:
    def __init__(self):
        n = CONFIG['tree']
        self.h = rng.random(n)
        self.radius = (1-self.h)**.93*(74+34*rng.random(n))
        self.theta = rng.random(n)*TAU
        self.green = rng.choice([GOLD,PINE,MILK,ICE],n,p=[.02,.76,.15,.07])
        self.bulbs = np.random.default_rng(25).random((3,int(1.45*n)))
        self.u = rng.random(CONFIG['ribbon'])
        self.spread = rng.normal(0,1,(len(self.u),2))
        self.stars = rng.uniform([0,0],[W,H],(CONFIG['snow'],2))
        self.fall = rng.random(len(self.u))
        self.pools = {}
        self.drift = rng.random((3,3600))
        self.spin = self.scatter = 0.
        self.expand = False
        self.snow_on = True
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
            if key=='bulbs':
                pool.size[:]=rng.choice(3,len(xy),p=[.22,.60,.18])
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
        pool.integrate(xy,rgb,power,self.dt,self.time)
        self.active.append(pool)

    def tree(self):
        t,turn = self.t,self.time*.31+self.spin
        h,r = self.h,self.radius
        a = self.theta+turn
        xy = np.column_stack([480+r*cos(a),398-280*h+sin(a)*r*.23])
        grow = smooth(0,.72,t-2.32-5.2*h)
        light = grow*(.27+.66*smooth(3.7,4.5,t-7.45*h))
        tint = self.green
        self.emit('tree',xy,tint,light*(.32+.19*sin(a)))
        # 细小的冰蓝灯光随枝条明灭。
        height,angle,radius=self.bulbs
        h=.87*(1-np.sqrt(height))
        a=angle*TAU+turn
        r=103*(1-h)**.86*np.sqrt(radius)
        lights=np.column_stack((480+r*cos(a),388-272*h+.24*r*sin(a)))
        power=smooth(0,.48,t-2.3-5.2*h)*(1-smooth(.43,.87,h))
        power*=1-smooth(0,.75,self.scatter)
        self.emit('bulbs',lights,ICE,power*(.13+.09*sin(a))*(1-self.end))
        # 12–20 秒，光带舒展，20–27 秒，一道细光沿曲线升到树顶。
        u = (self.u+self.time*.021)%1
        a = u*TAU*4.55+turn
        breath = 1+.075*sin(1.1*(t-12))*smooth(12,14,t)*(1-smooth(18,20,t))
        r = (1-u)**.93*122*breath
        q = np.column_stack((480+r*cos(a),370-255*u+r*.14*sin(a)))
        width=(1.5+8*self.fall**1.75)*(1-.64*u)
        q += self.spread*width[:,None]
        front=smooth(3.7,4.55,t-7.45*u)
        f = (.35+.65*front)*(.49+.46*np.exp(-((u-(t-20)/6)/.06)**2))
        self.emit('ribbon',q,np.where(self.u>.70,MILK,ICE),
                  f*(.52+.51*sin(a))*(1-.71*u)*smooth(0,.35,t-2.1-5.2*u))

        if self.decor_on:
            self.decor(turn)
        if self.silk_on:
            self.silk(turn)
        # 树心的星尘沿径向逐渐淡出
        level,theta,seed=self.drift
        age=(seed+self.time*.088)%1
        angle=theta*TAU+turn+.35*sin(age*3+theta*8)
        dist=(12+176*age)*(1-.85*level)
        dust=np.column_stack((480+dist*cos(angle),393-276*level+.19*dist*sin(angle)))
        alpha=.34*smooth(0,.18,age)*(1-smooth(.28,1,age))*smooth(1,4,t)
        self.emit('drift',dust,np.where(seed<.5,ICE,PINE),alpha*smooth(0,.56,t-2.3-5.2*level))

    @staticmethod
    def make_decor():
        points = []
        for i,u in enumerate(CONFIG['ornaments']):
            flake = i in (1,3,4,6,9,11,12)
            size = (6.5 if flake else 5.0)*(1-.34*u)
            def dot(x,y,b=1):
                points.append((u,x*size,y*size-9*(1-.34*u),MILK if flake else GOLD,b))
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
        r=122*(1-u)**.93
        tilt=.105*sin(self.time*1.7+u*70)
        xy=np.column_stack((480+r*cos(a)+x*cos(tilt)-y*sin(tilt),
                            370-255*u+.14*r*sin(a)-x*sin(tilt)-y*cos(tilt)))
        glow=.32+.27*np.maximum(0,cos(self.time*2.1+u*80))**16
        power=b*glow*smooth(-.42,.36,sin(a))*smooth(3.5,5.1,self.t-u*5)
        self.emit('decor',xy,color.astype(int),power*(1-smooth(.03,.6,self.scatter)))

    def silk(self, turn):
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
        self.emit('silk',xy,np.where(self.glint>.92,MILK,ICE),
                  .48*power*(1-.57*self.scatter)*smooth(0,.5,self.t-2.3-5.2*u))

    # ── 时间轴 ─────────────────────────────────────────────────────────
    def timeline(self, elapsed, dt):
        self.time,self.dt = elapsed,dt
        self.t = t = scene_phase(elapsed)
        self.scatter+=(float(self.expand)-self.scatter)*(1-math.exp(-4*dt))
        self.active = []
        self.end = smooth(27,28.45,t)
        self.burst = smooth(28.45,29.9,t)
        self.tree()
        if self.snow_on:
            self.snow()
        return self.active

    def snow(self):
        elapsed=self.time*CONFIG['snow_speed']
        x,y = self.stars.T
        depth=(np.arange(len(x))*11+13)%16/16
        sway=(3+depth*12)*(sin(.51*elapsed+x)+.45*sin(.24*elapsed+y)+.7*sin(.29*elapsed))
        px=x+sway
        py=(y+elapsed*(10+depth*28+4*sin(x)))%(H+40)-20
        power=(.35+.44*depth)*(.23+.77*smooth(54,192,abs(px-W/2)))*(1+.28*self.end)
        # 远景光点越过下边缘后直接回到上方，避免积分时划过全屏。
        xy=np.column_stack((px,py))
        if 'snow' in self.pools:
            pool=self.pools['snow']
            reset=abs(pool.position[:,1]-py)>H/2
            pool.position[reset]=xy[reset]
            pool.velocity[reset]=0
        self.emit('snow',xy,MILK,power)
        self.pools['snow'].size[:]=(depth>.71).astype(int)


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
        # 背景只绘制一次，单独合成以免连续叠加改变夜色。
        y,x=np.mgrid[:H,:W]
        dx=(x-W/2)/W
        dy=y/H
        horizon=1-smooth(.59,.69,dy)
        def haze(x,y):
            return np.exp(-x*x-y*y)[:,:,None]
        rgb=[2.,3.,10.]+haze(dx*2,(dy-.52)*2)*[6.,12.,34.]
        rgb+=haze((dx+.14)*4,(dy-.64)*7)*horizon[:,:,None]*[2.,16.,88.]
        rgb+=haze(dx*5,(y-409+dx*28)/23)*[7.,21.,80.]
        rgb+=haze(dx*12,(y-409+dx*28)/10)*[20.,37.,85.]
        rgb*=1-.82*haze(dx*44,(y-409)/3)
        pg.surfarray.blit_array(self.sky,rgb.swapaxes(0,1).astype('uint8'))
        self.branches=self.make_pine()
        self.title=None
        script=Path('/System/Library/Fonts/Supplemental/SnellRoundhand.ttc')
        if script.exists():
            pg.font.init()
            self.title=pg.font.Font(str(script),31).render('Merry Christmas',True,(237,220,218))
        for j in range(16500):
            x,y=rng.uniform([0,0],[W,H]) if j<1740 else rng.normal([480,411],[139,37])
            self.sky.set_at((int(x),int(y)),tuple(rng.uniform(.05,.68)**1.68*PALETTE[rng.choice([MILK,ICE,ICE])]+[1,3,14]))
        self.star=pg.Surface((150,150)).convert()

        self.crown=self.make_crown()
        self.ages=np.linspace(0,.82,390)
        self.dust=rng.normal(0,1,(len(self.ages),2))*self.ages[:,None]**1.4*5

    @staticmethod
    def make_pine():
        # 缓存各层针叶的局部坐标和霜色，随树身一起转动。
        source=np.random.default_rng(121225)
        x,y,z,colors=[],[],[],[]
        for j in range(13):
            h=1-(1-j/13)**1.28
            radius=108*(1-h)**.95*(.72 if j==0 else 1)
            arms=round(5+9*(1-h)**.6)
            for i in range(arms):
                angle=TAU*(i+source.normal(0,.15))/arms+j*2.4
                length=radius*source.uniform(.8,1.08)
                t=np.repeat(np.linspace(.1,1,round(9+length*.23)),10)
                u=source.random(t.size)
                reach=(3+length*.23)*(1-.76*t)
                r=t*length+reach*u*.72+source.normal(0,1.7,t.size)
                v=reach*u*np.repeat(np.where(source.random(t.size//10)>.5,1,-1),10)
                a=angle+source.normal(0,.11)*t
                x.append(r*cos(a)-v*sin(a))
                z.append(r*sin(a)+v*cos(a))
                lift=source.uniform(17,32)*(1-.65*h)
                y.append(378-262*h-lift*(1.7*t*t-1.1*t)-reach*.76*u*u+source.normal(0,2.6,t.size))
                light=(.17+1.36*t**1.5)*(.15+.85*source.random(t.size)**2)*(.6+.7*u)
                ice=source.random(t.size)**3
                colors.append((light[:,None]*([29,205,132]+ice[:,None]*[176,114,158])).clip(0,255).astype('uint8'))
        return tuple(np.concatenate(arr) for arr in (x,y,z,colors))

    def draw_pine(self,e):
        if e.t<2.1 or e.scatter>.8:return
        amount=1-smooth(0,.8,e.scatter)
        angle=e.time*.31+e.spin
        x,y,z,palette=self.branches
        px=(480+(x*cos(angle)-z*sin(angle))*(2-amount)).astype(int)
        py=(y+.12*(x*sin(angle)+z*cos(angle))).astype(int)
        visible=py>380-54*(e.t-2.2)
        if amount>.4:
            pg.draw.polygon(self.screen,(16,14,20),[(477,360),(483,360),(486,409),(474,409)])
        pixels=pg.surfarray.pixels3d(self.screen)
        pixels[px[visible],py[visible]]=palette[visible]*amount
        del pixels

    @staticmethod
    def make_crown():
        # 四倍采样，按五角星切面的朝向分别着色。
        size=448
        mid=size//2
        y,x=np.mgrid[-mid:mid,-mid:mid]
        r=np.hypot(x,y)
        glow=.47*np.exp(-(r/94)**2)+.33*np.exp(-(r/48)**2)
        pixels=glow[:,:,None]*[255,236,196]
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
        for face,gold in [(1,[255,221,162]),(2,[255,247,212])]:
            use=faces==face
            f=np.clip(r[use,None]/51,0,1)**.84
            pixels[use]=(1-f)*[255,255,249]+f*gold
        result=pg.surfarray.make_surface(np.clip(pixels,0,255).astype('uint8').transpose(1,0,2)).convert()
        pg.draw.lines(result,(255,249,202),True,points,4)
        return result

    def draw_flight(self,e):
        if e.t>8.5 or e.scatter>.9:return
        t=e.t-self.ages
        turn=e.time*.31+e.spin
        u=np.clip((t-2.1)/5.2,0,1)
        a=TAU*4.55*u+turn
        r=108*(1-u)**.84
        x=480+r*cos(a)
        y=370-255*u+.14*r*sin(a)-20*smooth(7.3,7.65,t)
        # 两次反弹后衔接当前旋转角度下的螺旋线。
        q=np.clip((t-1.65)/.45,0,1)
        x=540+(x-540)*q
        y=388+(y-388)*q-155*q*(1-q)
        q=np.clip((t-.91)/.74,0,1)
        x=np.where(t<1.65,430+110*q,x)
        y=np.where(t<1.65,388-445*q*(1-q),y)
        q=t/.91
        x=np.where(t<.91,25+405*q,x)
        y=np.where(t<.91,35+353*q*q,y)
        fade=1-smooth(7.55,8.4,e.t)
        strength=(7.98*fade*(1-self.ages/.82)**1.5*(t>=0)).astype(int)
        pts=(np.column_stack((x,y))+self.dust-3).round().astype(int)
        use=strength>0
        self.canvas.fblits(zip(map(self.bank.__getitem__,(24+strength[use]).tolist()),
                               pts[use].tolist()),pg.BLEND_ADD)
        for when,cx in ((.91,430),(1.65,540)):
            age=(e.t-when)/.6
            if 0<age<1:
                w=round(52*math.sqrt(age))+3
                pg.draw.ellipse(self.canvas,tuple(PALETTE[MILK]*(1-age)**2),
                                (cx-w,388-w//5,2*w,max(2,2*w//5)),1)
        size=17*(1-smooth(7.45,7.75,e.t))
        if size<1:return
        color=tuple(PALETTE[MILK])
        for i in range(6):
            theta=i*TAU/6+e.t*2.8
            arm=pg.Vector2(math.cos(theta),math.sin(theta))*size
            c=pg.Vector2(x[0],y[0])
            pg.draw.aaline(self.canvas,color,c,c+arm)
            for f in (.42,.7):
                for side in (-45,45):
                    pg.draw.aaline(self.canvas,color,c+arm*f,c+arm*f+arm.rotate(side)*.29)

    def draw_globes(self,e):
        if not e.decor_on or e.scatter>.46 or e.t>27.6:return
        for i in range(24):
            h=.073+.69*(i/24)**1.16
            a=i*2.4+.54+e.time*.31+e.spin
            r=109*(1-h)**.92
            fade=smooth(.13,.59,math.sin(a))*smooth(3.2,4.4,e.t-5.2*h)
            fade*=(1-smooth(26.8,27.6,e.t))*(1-smooth(0,.46,e.scatter))
            size=round((4+1.7*math.sin(i*7)**2)*(1-.54*h)*fade)
            if size<1:continue
            x=round(480+r*math.cos(a))
            y=round(388-272*h+.24*r*math.sin(a))
            pg.draw.circle(self.screen,PALETTE[GOLD]*.67,(x,y),size)
            pg.draw.circle(self.screen,(167,42,32) if i%3==0 else (175,94,32),(x,y),size-1)
            pg.draw.circle(self.screen,PALETTE[MILK],(x-size//3,y-size//2),1)

    def draw_crown(self,e):
        reveal=smooth(7.43,7.93,e.t)*(1-e.end)*(1-e.scatter)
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
        for p in emitter.active:
            # 离散的色阶只用于选择缓存，颜色与透明度连续积分。
            alpha=(np.minimum(1,p.alpha)*7.45).astype(int)
            use=alpha>0
            rgb=p.color[use]
            color=np.where(rgb[:,0]<115,PINE,np.where(rgb[:,1]<92,RED,
                  np.where(rgb[:,2]<165,GOLD,np.where(rgb[:,1]<206,ICE,MILK))))
            size=p.size[use]
            idx=(color*3+size)*8+alpha[use]
            coords=(p.position[use]-(np.array([3,5,9])[size])[:,None]).round().astype(int)
            self.canvas.fblits(zip(map(self.bank.__getitem__,idx.tolist()),coords.tolist()),pg.BLEND_ADD)
        self.draw_flight(emitter)
        self.starburst(480,96,14*math.exp(-((t-7.68)/.16)**2)*(1-emitter.scatter),t)
        self.starburst(480,270,56*math.exp(-((t-28.52)/.21)**2),t*.9)
        pg.transform.smoothscale(self.canvas,self.low.get_size(),self.low)
        pg.transform.smoothscale(self.low,(W,H),self.soft)
        self.soft.fill((148,132,145),special_flags=pg.BLEND_MULT)
        self.screen.blit(self.sky,(0,0))
        self.draw_pine(emitter)
        self.screen.blit(self.canvas,(0,0),special_flags=pg.BLEND_ADD)
        self.screen.blit(self.soft,(0,0),special_flags=pg.BLEND_ADD)
        self.draw_globes(emitter)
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
            if ev.type==pg.MOUSEMOTION and anchor:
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
                    marks=[0,4,12,20]
                    t=scene_phase(elapsed)
                    elapsed=(next((q for q in marks if q>t),12) if ev.key==pg.K_RIGHT
                             else next((q for q in marks[::-1] if q<t-.15),0))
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
