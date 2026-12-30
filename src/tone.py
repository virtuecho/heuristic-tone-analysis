import sys
import base64,zlib
W=zlib.decompress(base64.b85decode('c-jTQJ5z%&003bBl(Q~w4i44pom#K<DYQ@`r6d#x2_f<bAk@-_R=M-8gHG=1=I`?RGEr|5%0Peyyw$Zp`<hA0XgTrY=!M1*4s)2<)A#a~k;PMro%JXM+vM20D1LP=D~nnho)-GcZJo{MorEBjhbF)ylgPoO5`ufMf{rFIFxBu+%u$egTe{K=Ia(TV*5mZZ47#x6x{MJ*u2NUSIx4Un<<pQ-q}jyjIy!T4nzVCwbDKmfa)zYAImKl!Zq7mK+hhC5R1llZVy`(-$7hynzsVdl;94k-(<<}JlL^0L{WgDWDRR@_7iFx6j&aai*~7bs${dzDI<)qm@B5{$M$dt>5Tk7C!%zF8;ot9Szu!M9H0xXOYe)o7rCpX|Lv&^u4fpnLT^V^-uo&M=C2F+eF!aV~`lD7L-F#W#VL|T)%YQftvgZ'))
def predict(text):
 t=text
 s=t.strip();t=t.strip().lower().encode();n=sum(W[(a*31+b)%361]-127 for a,b in zip(t,t[1:]));n=(n*16//(abs((len(s.split())-sum(map(str.isupper,s))))+1));return('hostile','neutral','friendly')[(n>-248)+(n>16)]
if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
