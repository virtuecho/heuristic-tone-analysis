import re
def predict(t):s=re.search;t=t.lower();return s(r'\b(your|stupid|ignorant|hate|idiot|wow|yourself|dumb|bunch|thinks|worry|strawman|smoking|impression|substance|violating)\b',t)and'hostile'or s(r'\b(you|oh|suppose|millions|kill|mythology|dead|police|rational|car|yours|hands|emotional|sin|family|lying|comment|stage|lies)\b',t)and'neutral'or'friendly'
