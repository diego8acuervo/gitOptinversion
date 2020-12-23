# -*- coding: utf-8 -*-
"""
@author: Diego Ochoa
Importa los datos desde un archivo CSV. Asume la columna fecha como el índice
En Windows 10@64bits se requiere especificar codificación cp1252, NA Values y 
los separadores de las columnas.Devuelve el portafolio que maximiza el coeficiente de Sharpe para
una tasa libre de riesgo 
"""
#Bibliotecas necesarias
import numpy as np #Cálculo de matrices y manejo de vectores
import pandas as pd #Funcioens estadísticas
import scipy.optimize as sco #Optimización de algebra lineal
import matplotlib.pyplot as plt #Graficador
import blpapiwrapper as blp
import Optiport as op
import datetime as dt

#Instancia de API de Bloomberg
api=blp.BLP()
#%% Extracción , Transformación y Limpieza de los datos
#tickers=['ACWI Index','BFU5TRUU Index','COFX Index','COLCAP Index','COONIBR Index','FONVAL CB Equity'
#         ,'CTES Index','CUVR Index','INMOVAL CB Equity']
#
#nombres=['Acc_USD','RFUSD','DólarVista','Acc_COP','RFIBR_COP','RFMP_COP','RFUVR_COP','Liquidez','Inmuebles']
#
#tickers=sorted(tickers)
#activos=dict(zip(tickers,nombres))
#
## Aquí lo que importa es la 30 días
#precios=blp.simpleHistoryRequest(tickers,['PX_LAST'],startDate=dt.datetime(2018,1,1),endDate=dt.datetime.now(),periodicity='MONTHLY')

precios=op.allianzFondos(perfil)
rotulos=precios.columns.to_list()
precios.dropna(inplace=True)
#for i in range(len(rotulos)):
#    rotulos[i]=rotulos[i][0]
#    rotulos[i]=activos[rotulos[i]]
#precios.columns=rotulos
#precios.dropna(inplace=True)
#precios = precios.reindex(sorted(precios.columns), axis=1)
#precios['Acc_USD']=precios['Acc_USD']*precios['DólarVista']
#precios['RFUSD']=precios['RFUSD']*precios['DólarVista']


#Calcula retornos aritméticos
retornos=precios.pct_change()
#Limpia los no disponibles
retornos=retornos.dropna()
#Toma las dimensiones de la matriz en términos de columnas.
numAssets=retornos.shape[1]
cumret=np.cumprod(retornos+1)

#%% Procesamiento
#Función que Calcula Promedios, desviaciones estándar y covarianzas...
#Calcula Retornos
rf = 0.03  #Tasa libre de riesgo anual=IPC+4 con IPC=3%
dur = 1
numPerAnual= 12/dur
windowedData = retornos[::dur]

def statPort(wghts,mu,CovMat):
    portRetorno = np.sum( mu*wghts )
    portStdDev = np.sqrt(np.dot(wghts.T, np.dot(CovMat, wghts))) 
    
    return portRetorno, portStdDev

#Rets aritmeticos
#rets = (windowedData - windowedData.shift(-1)) / windowedData.shift(-1)
#Rets logaritmicos
rets = retornos
retMediodiario = rets.mean()
covarianza = rets.cov()

#%% Montecarlo
numPortfolios = 10000
#Nuevo Gráfico
plt.figure(figsize=(8,6))
#Deposita los resultados (Retorno, Vol y Sharpe) en este contenedor poblado
#inicialmente con ceros
results = np.zeros((3,numPortfolios))
#Calcula para cada portafolio
for i in range(numPortfolios):
    #Obtiene numAssets números aleatorios y divide por la suma para 
    #convertirlos en ponderaciones 
    wghts = np.random.random(numAssets)
    wghts /= np.sum(wghts)
    
    #Calcula retorno esperado y volatilidad de cada portafolio...
    pret, pvar = statPort(wghts, retMediodiario, covarianza)
    
    #Anualiza el rets y vols, calcula Sharpe Ratio, almacena en results
    results[0,i] = pret*numPerAnual
    results[1,i] = pvar*np.sqrt(numPerAnual)
    results[2,i] = (results[0,i] - rf)/results[1,i]
    
#Grafica resultados del montecarlo en ponderaciones de port 
plt.scatter(results[1,:], results[0,:], c=results[2,:], marker='o')


#%% Determinación de portafolios eficientes
#Encuentra la frontera eficiente, los retornos del 9% y 26%  se ajustan para empatar con 
#el promedio de los retornos calculados previamente
retMin=min(results[1,:])
retMax=max(results[0,:])

rango = np.linspace(0.04, retMax, 20)/(12./dur)

#Extrae la volatilidad de los portafolios
def getPortVol(wghts, mu, CovMat):
    '''   
    INPUT
    wghts: array con las ponderaciones del portafolio
    mu: promedio del retorno observado
    covMatrix: Matriz de varianzas y covarianzas
    
    OUTPUT
    Volatilidad del portafolio
    '''
    return statPort(wghts, mu, CovMat)[1]
#Optimiza encontrando el menor nivel de volatilidad para un nivel de retorno

#%%LIMITES
limites={'Conservador':[(0.,0),(0.,0.2),(0.,0),(0.,1),(0.,0),(0.0,0),(0.,0),(0.,0),(0.,0)],
            'Enfocado':[(0.,0),(0.,0.5),(0.,0),(0.,0.5),(0.,0.2),(0.0,0),(0.,0),(0.,0.1),(0.,0)],
            'Motivado':[(0.,0.5),(0.,0.7),(0.,0.1),(0.,0.3),(0.,0.5),(0.0,0.075),(0.,0.5),(0.,0.10),(0.,0.075)],
            'Explorador':[(0.,0.7),(0.,0.8),(0.,0.25),(0.,0.2),(0.,0.8),(0.0,0.3),(0.,0.7),(0.,0.3),(0.,0.3)],
            'Aventurero':[(0.,1),(0.,0.9),(0.,0.3),(0.,0.2),(0.,0.9),(0.0,0.4),(0.,1),(0.,0.4),(0.,0.4)],
            'Pionero':[(0.,1),(0.,1),(0.,1),(0.,1),(0.,1),(0.0,1),(0.,1),(0.,1),(0.,1)],
            }
dfBounds=pd.DataFrame.from_dict(limites,orient='index')
dfBounds.columns=unidades.columns.drop('Benchmark').to_list()
dfBounds


def EfficientRet(mu, CovMat, retObj,limites):
    '''
    Utiliza el optimizador de Scipy (Scipy.optimize) para encontrar el portafolio de mínima volatilidad
    en cada nivel de retorno
    
    INPUT
    mu: mean values of each asset's returns
    covMat: covariance of each asset in the portfolio
    retObj: APR of target expected return
    
    OUTPUT
    Diccionario con el resultado de la optimización
    '''
    numAssets = len(mu)
    args = (retMediodiario, covarianza)
    def getPortRet(wghts): #Extrae el retorno medio del portafolio
        return statPort(wghts, retMediodiario, covarianza)[0]
    #Restricciones del optimizador 
    restricciones = ({'type': 'eq', 'fun': lambda x: getPortRet(x) - retObj},
                   {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                   )
    b_=limites['Explorador']
    #Optimizador convexo de scipy    
    return sco.minimize(getPortVol, np.ones([numAssets]) / numAssets, args=args, method='SLSQP', bounds=b_, constraints=restricciones)
 
# Deriva la frontera eficiente de Markowitz...
def fronteraEficiente(mu, CovMat, rango,limites):
    '''    
    INPUT
    mu: Retorno medio de cada uno de los activos
    CovMat: Matriz de Covarianzas de los activos 
    rango: Zona de retornos esperados objetivo
    
    OUTPUT
    Diccionario con el resultado de las optimizaciones...
    '''
    #Deposita los resultados en una lista effPorts
    effPorts = []
    for ret in rango:
        effPorts.append(EfficientRet(mu, covarianza, ret,limites))      
    return effPorts

portsFrontera = fronteraEficiente(retMediodiario, covarianza, rango,limites)
plt.plot([p['fun']*np.sqrt(numPerAnual) for p in portsFrontera], rango*numPerAnual, marker='x')

plt.figure()
plt.pie(portsFrontera[13].x,labels=precios.columns.values, autopct='%1.1f%%')
plt.title('Distribución por Asset Class')

#
