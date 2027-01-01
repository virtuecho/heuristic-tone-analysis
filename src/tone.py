import sys
import base64,struct,zlib
W=zlib.decompress(base64.b85decode('cmV~$fo%go5Cow_@-K7lzhJ{-Cn~O<l^7P)*yxSS)3^aESHV8gupujBiQ4@0?ZwbraxkyAncEn6K1MUwVAZzclTdb(?%v}53h7m5ZFwQL)}6K7X3H$!;C8HC)2>nT-dY1rmDcp?mXXD@N!!LoV*tkwjXDZT'))
R=dict(struct.iter_unpack('<Hb',base64.b85decode(';{djF2C`}$O|c%gFf^wgR=deuOq6K0?{u}oh_C&Ojry6j6P>mwqP%OVwwJJvG_$)!y17x%Ul-9zlGTCu;kgXvxGU>Y')))
def predict(text,scores=False):
 t=text
 s=t.strip();m=sum(R.get(zlib.crc32(w.strip('.,;:\'?!()[]"-').encode())%65536,0) for w in t.lower().split());t=s.lower().encode();n=sum(W[(a*961+b*31+c)%375]-7 for a,b,c in zip(t,t[1:],t[2:]))*4+m;n=n*16//max(5,len(s.split())+1);d=2*n+[46,6,78,22][('!' in s)+2*(any(map(str.isdigit,s)))];e=[-80,-90][s[:1].isupper()];return(d,-e)if scores else('neutral','friendly','hostile')[(abs(d)+e>0)*(1+(d<0))]
if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
