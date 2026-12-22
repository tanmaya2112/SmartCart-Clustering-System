import pandas as pd
import matplotlib.pyplot as pt
import seaborn as sn
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from kneed import KneeLocator
from sklearn.metrics import silhouette_score
from sklearn.cluster import AgglomerativeClustering


df=pd.read_csv("smartcart.csv")
df.head() #to check

df["income"]=df["Income"].fillna(df["Income"].median())
df.isnull().sum() #to check
df.head() #to check


#Age
df["Age"]=2026-df["Year_Birth"]
df.head() #to check

#customer joining date
df["Dt_Customer"]=pd.to_datetime(df["Dt_Customer"],dayfirst=True)
reference_data=df["Dt_Customer"].max()
df["Customer_Tenure_Days"]=(reference_data-df["Dt_Customer"]).dt.days

df.columns #to check

#Spending
df["Total_Spending"]=df["MntWines"]+df["MntFruits"]+df["MntMeatProducts"]+df["MntFishProducts"]+df["MntSweetProducts"]+df["MntGoldProds"]
#children
df["Total_children"]=df["Kidhome"]+df["Teenhome"]
#Education
df["Education"].value_counts()

#we will divide our education data in 3 catogries Undergraduate,Graduate,Postgradate
df["Education"]=df["Education"].replace({
    "Basic":"Undergraduate","2n Cycle":"Undergraduate",
    "Graduation":"Graduate",
    "Master":"Postgraduate","PHD":"Postgraduate"
})
df["Education"].value_counts()

#Marital Status
df["Marital_Status"].value_counts()

df["Living_With"]=df["Marital_Status"].replace({
    "Married":"Partner","Together":"Partner",
    "Single":"Alone","Divorced":"Alone",
    "Widow":"Alone","Absurd":"Alone","YOLO":"Alone"
})

df["Living_With"].value_counts()
df.head()#to check

cols=["ID","Year_Birth","Marital_Status","Kidhome","Teenhome","Dt_Customer"]
spending_cols=["MntWines","MntFruits","MntMeatProducts","MntFishProducts","MntSweetProducts","MntGoldProds"]
cols_to_drop=cols+spending_cols
df_cleaned=df.drop(columns=cols_to_drop)

df_cleaned.shape #to check

df_cleaned.head()#to check

cols=["Income","Recency","Response","Age","Total_Spending","Total_children"]
#relative plots of some features- pair plots
sn.pairplot(df_cleaned[cols])

 #Remove outliers
print("data size with otliers:",len(df_cleaned))
df_cleaned=df_cleaned[(df_cleaned["Age"]<90)]
df_cleaned=df_cleaned[(df_cleaned["Income"]<600_000)]

print("data size without outliers:",len(df_cleaned))

corr=df_cleaned.corr(numeric_only=True)

pt.figure(figsize=(8,6))
sn.heatmap(
    corr,
    annot=True,
    annot_kws={"size":6},
    cmap="coolwarm"
)#more +ve correalition then red -ve correalition then blue

df_cleaned.shape #to check

df.head() #to check

ohe=OneHotEncoder()
cat_cols=["Education","Living_With"]
enc_cols=ohe.fit_transform(df_cleaned[cat_cols])

enc_df=pd.DataFrame(enc_cols.toarray(),columns=ohe.get_feature_names_out(cat_cols),index=df_cleaned.index)
df_encoded=pd.concat([df_cleaned.drop(columns=cat_cols),enc_df],axis=1)

df_encoded.shape #to check
df_encoded.head() #to check

#Scaling our data
x=df_encoded
scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)

#Visualize
x_scaled.shape #to check


pca=PCA(n_components=3)#for 3d
x_pca=pca.fit_transform(x_scaled)
pca.explained_variance_ratio_ #array([0.25054883, 0.10268464, 0.09131778])

#plot
fig=pt.figure(figsize=(8,6))
ax=fig.add_subplot(111,projection="3d")
ax.scatter(x_pca[:,0],x_pca[:,1],x_pca[:,2])
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_zlabel("PCA 3")
ax.set_title("3d projection")

pca.explained_variance_ratio_ #array([0.25054883, 0.10268464, 0.09131778])

#Analyze K value
#1.Elbow Method

wcss=[]
for k in range(1,11):
    kmeans=KMeans(n_clusters=k,random_state=42)
    kmeans.fit_predict(x_pca)
    wcss.append(kmeans.inertia_)

knee=KneeLocator(range(1,11),wcss,curve="convex",direction="decreasing")
optimal_k=knee.elbow

print("best k:",optimal_k) #best k=4

#plot
pt.plot(range(1,11),wcss,marker='o')
pt.xlabel("K")
pt.ylabel("wcss")

#Silhouette Score
scores=[]
for k in range(2,11):
    kmeans=KMeans(n_clusters=k,random_state=42)
    labels=kmeans.fit_predict(x_pca)
    score=silhouette_score(x_pca,labels)
    scores.append(score)

#plot
pt.plot(range(2,11),scores,marker='o')
pt.xlabel("K")
pt.ylabel("silhouette_score")

#combined plot
k_range=range(2,11)
fig,ax1=pt.subplots(figsize=(8,6))
ax1.plot(k_range,wcss[:len(k_range)],marker="o",color="red")
ax1.set_xlabel("K")
ax1.set_ylabel("WCSS")
ax2=ax1.twinx()
ax2.plot(k_range,scores[:len(k_range)],marker="x",color="yellow",linestyle="--")
ax2.set_ylabel("SS")

kmeans=KMeans(n_clusters=4,random_state=42)
labels_kmeans=kmeans.fit_predict(x_pca)

fig=pt.figure(figsize=(8,6))
ax=fig.add_subplot(111,projection="3d")
ax.scatter(x_pca[:,0],x_pca[:,1],x_pca[:,2],c=labels_kmeans)

#Agglomerative clustering
agg_clf=AgglomerativeClustering(n_clusters=4,linkage="ward")
labels_agg=agg_clf.fit_predict(x_pca)

fig=pt.figure(figsize=(8,6))
ax=fig.add_subplot(111,projection="3d")
ax.scatter(x_pca[:,0],x_pca[:,1],x_pca[:,2],c=labels_agg)

#Characterization of clusters

x["cluster"]=labels_agg
x.head() #to check

# pal=["red","blue","yellow","green"]
# sn.countplot(x=x["cluster"],palette=pal,hue=x["cluster"],legend=False, ax=pt.subplot(111))

#Income & Spending patterns
# sn.scatterplot(x=x["Total_Spending"],y=x["Income"],hue=x["cluster"],palette=pal)

#cluster 0=Red
#high income, high spending
# cluster 1=blue
#low income , low spending
#cluster 2=yellow
#moderate or high income , high spending
# cluster  3=green 
# low income, low spending

#cluster summry
cluster_summary=x.groupby("cluster").mean()
print(cluster_summary)