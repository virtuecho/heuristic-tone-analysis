import re
def predict(t):s=re.search;t=t.lower();return s(r'\b(your|stupid|ignorant)\b',t)and'hostile'or s(r'\b(you|oh)\b',t)and'neutral'or'friendly'
