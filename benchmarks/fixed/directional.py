import re
def predict(t):
 a=re.findall('[a-z]+',t.lower())
 if 'you' not in a:return 'neutral'
 i=a.index('you')
 l=a[max(0,i-2):i]
 r=a[i+1:i+5]
 for y,v,n in [('friendly','admire respect thank appreciate praise','brilliant wise helpful thoughtful considerate hero genius lifesaver champion star'),('hostile','despise hate detest loathe ridicule','useless incompetent cruel rude foolish fool liar coward jerk bully')]:
  if set(v.split())&set(l) or set(n.split())&set(r):return y
 return 'neutral'
