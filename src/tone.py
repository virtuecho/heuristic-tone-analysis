import re,sys,zlib,base64
W=zlib.decompress(base64.b85decode('O;J(q_aF$niuc%Qm@?&?6QlB9mT>q_c>28<+R>#g4-ano567*S#9K25c;VA1ZE0j<aD~cq>5K#4@UbW*;*E=}ApMx8gC<iO<%~m5TCp4j7W(!U<Jf9>^j()GmRL|b&FTM!Q0dwjR>4Kl94rn6Yt@T+Kaf>&{dB>Nd%Mt$MrOA_=JJJ+G!5<{A?%6bU3`$|)Jm`|!Cba<O06y$=oscKTu~t;nt4F9@!iW9_zJTdvEPB=!6OdnW-k%yO|@FOF|k^vKr1wUbyFc$ew$Awgdh9^i;VGkeM>sI6F07&TqagD2A+1vFtI->$B~(nzbSMkKa<p?-Xl)<vkMIPV=bgFZkvhQHY|y!QsCFG5}c!!tk{CVZr&@xM13Tdz-Oh5N%KHhTL!%kj06jHuiAw&>xlu*iW_MoYl?R!588k#rr<@-j&WU5>t{XL*Hx%_(C!wjYRmRo4xjp9`Jr3FK`n2i&~E2^n*RX'),-15).decode().split(';')
def predict(text):
 s=re.sub(r' (not|never|\w+n t) ((an?|so|very) )?\w+','',' '+re.sub('[^a-z]+',' ',re.sub('"[^"]*"|“[^”]*”',' ',text.lower())))
 n=sum(i for i,g in enumerate(W,-6)if g and re.search(r'\b('+g+r')((?<=\w{3})(e?s|ing?|ed|ers?))?\b',s))
 return('neutral','friendly','hostile')[(n>1)-(n<-2)]
if __name__=='__main__':
 if'--train'in sys.argv[1:2]:sys.path[0]+='/..';import discovery.train as m;m.run()
 else:print(predict(' '.join(sys.argv[1:])))
