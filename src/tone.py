import sys
import base64,struct,zlib
W=zlib.decompress(base64.b85decode('c-jq(u@S;R5CcO>qXNd?fd7t=8Ia_R#CJynep~@<@(OomS1;R?#ZR+Jg28fjHl!_y0n%!eXiqr}R0t-e<MC@U<|=KprF9#9`g}c+zz5UwzFj4j-80Ws<1MO{5M4WSM4aZjqfhb^$H6!}4`<;PF;gQ;?zw-%<}cxpci8M3=eElqVn$cr'))
R=dict(struct.iter_unpack('<Hb',base64.b85decode(';{djF2C`}$O|c%gFf^wgR=deuOq6K0?{u}oh_C&Ojry6j6P>mwqP%OVwwJJvG_$)!y17x%Ul-9zlGTCu;kgXvxGU>Y')))
def predict(text,scores=False):
 t=text
 s=t.strip();m=sum(R.get(zlib.crc32(w.strip('.,;:\'?!()[]"-').encode())%65536,0) for w in t.lower().split());t=t.strip().lower().encode();n=sum((W[i//2]>>(i%2*4)&15)-7 for i in ((a*961+b*31+c)%375 for a,b,c in zip(t,t[1:],t[2:])))*4+m;n=n*16//(len(s.split())+1);d=2*n+[46,6,78,22][('!' in s)+2*(any(map(str.isdigit,s)))];e=[-82,-90][s[:1].isupper()];return(d,-e)if scores else('neutral','friendly','hostile')[(abs(d)+e>0)*(1+(d<0))]
if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
