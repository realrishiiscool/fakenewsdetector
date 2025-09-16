import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

def word_norm(text:str):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'http?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>+', '', text)
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)
    text = re.sub(r'\n', '', text)
    text = re.sub(r'\w*\d\w*', '', text)
    return text

f_data=pd.read_csv('Fake.csv')
t_data=pd.read_csv('True.csv')

f_data['label'] = 0
t_data['label'] = 1

total_data=pd.concat([f_data,t_data],axis=0)

total_data=total_data.drop(['title','subject','date'],axis=1)
x = total_data['text']
y = total_data['label']
v_f = TfidfVectorizer()
x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.2)
xvtr = v_f.fit_transform(x_tr)#x vector training tr = training
xvte = v_f.transform(x_te)#x vector testing te = testing
LR = LogisticRegression()
LR.fit(xvtr,y_tr)
#predictLR=LR.predict(xvte)

#score = accuracy_score(y_te,predictLR)
#print(score)
#print(classification_report(predictLR,y_te))

def predict_news(news:str):
    str= {'text':[news]}
    newsdf = pd.DataFrame(str)
    newstext = newsdf['text'].apply(word_norm)
    strv = v_f.transform(newstext)
    lr_predict = LR.predict(strv)
    if lr_predict[0] == 0:
        return "Fake"
    else:
        return "True"
def news():
    n=input(':')
    print(predict_news(n))


if __name__ == '__main__':
    news()