import sys
import base64,zlib
W=zlib.decompress(base64.b85decode('c-jrlu@S;B3`XIOl^B7ehgkH%QaYMga(eVD1Av_gSQGc}zI%BsNm*g3HCGj?u&yOk3c;e4D#22NToEz#V+Z1e=;n91O|yMSmMMIeC%^khD&nnKkx};VI;cYj2y3Dq)Rt6M4daVA_5l6dgwN^vU@jWGnWE-4j&hQ%5>9^tFG{r'))
def predict(text):
 t=text
 s=t.strip();t=t.strip().lower().encode();n=sum((W[i//2]>>(i%2*4)&15)-7 for i in ((a*961+b*31+c)%321 for a,b,c in zip(t,t[1:],t[2:])));n=((n*16//(abs((s.count('?')*16//(abs(n)+1)))+1))*16//(abs((n+s.count('!')))+1));return('hostile','neutral','friendly')[(n>-246)+(n>223)]
if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
