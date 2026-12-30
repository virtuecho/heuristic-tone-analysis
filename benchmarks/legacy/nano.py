import re
def predict(t):s=re.search;return s('fag|fuck|idiot|shit|shut up|suck',t,2)and'hostile'or s(r'\bplease|help|thank',t,2)and'friendly'or'neutral'
