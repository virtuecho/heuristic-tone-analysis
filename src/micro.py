import re,sys
def predict(t):
 n=sum(w for w,p in ((1,'good|help|hi|nice|please|sorry|thank you|thanks|would you'),(-2,'ass|asshole|bitch|cunt|dick|fag|faggot|fuck|fucking|idiot|shit|shut up|stupid|suck')) if re.search(r'\b('+p+r')\b',t.lower()))
 return ('neutral','friendly','hostile','hostile')[n]
if __name__=='__main__':print(predict(' '.join(sys.argv[1:])))
