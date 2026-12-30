import sys
import base64,zlib
W=zlib.decompress(base64.b85decode('c-jrl$!^m?7yw}I+<6KrUVw@dCnOG)kf4V)Gzkrk8=TZ;?C~uBZ1I|SCTX*{P_Y!XRV5C+aOsuzg6|2w!i_)x%jHz3F@OrWoC^SW#cDAnuUnt7vXat7Dpk68G^BDC9`6EoU7>Z$>t_!8NHr%O%7K35LXKGEFeZJ9Pgt<235I~HOj2O!nsL~h#DwGYEbc_ud|l4u5EOjC=~k0nS>7C7^8VGAE)7$k4tm!kTO)q)Eqzi^o%BdC-cE*8iOj6lFM2;3AOxw!_dMg;sfQ`OAM!VIDer~t1izy51|eX=kP;Jh&G^#3ji0h4yOFjshZmjTU1_?@Pi<nVzwfJ^tDQk}yD<Lqve5p^NmG!tGfjfWv+k*?wpw^?1jp7{!GDg`#^khK@N5%o+-F(1nx=E@<!xxW=UTS^d$7cN5FaA{4~XQ*fF~e|wOR>+?Eeb~M1dos`V%xR9`H67tJ6l`K^P=OvPP>=FlBK<E{z1P4#Yp2pwXB'))
def predict(text):
 t=text
 s=t.strip();t=t.strip().lower().encode();n=sum(W[(a*31+b)%424]-127 for a,b in zip(t,t[1:]));n=((n*16//(abs((s.count('?')+len(s.split())))+1))*(len(set(s))+sum(map(str.isupper,s))));return('hostile','neutral','friendly')[(n>-10374)+(n>2847)]
if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
