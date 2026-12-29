import re,sys
def predict(t):
 t=t.lower()
 if re.search(r'\b(idiot|moron|stupid|liar|shut up|get lost|jerk|loser|fuck|asshole|dumb|you suck)\b',t):return 'hostile'
 if re.search(r'\b(thanks?|please|sorry|nice|great|welcome|bravo|well done|happy to help)\b',t):return 'friendly'
 return 'neutral'
if __name__=='__main__':print(predict(' '.join(sys.argv[1:])))
