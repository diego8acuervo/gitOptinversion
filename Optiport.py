# -*- coding: utf-8 -*-
"""
Created on Tue Dec 27 12:14:50 2016

@author: Diego Fernando Ochoa C.

Calcula el portafolio resultante de Black-litterman a partir de ponderacones iniciales
( capitalizaciones d emercado) y expectativas de retorno y covarianza sobre los activos
"""
#%%Bibliotecas necesarias

import numpy as np #Cálculo de matrices y manejo de vectores
import pandas as pd #Funciones estadísticas
import scipy.optimize as sco #Optimización de algebra lineal
import datetime as dt
from pylab import *
import matplotlib.pyplot as plt #Otro graficador
plt.rcParams['figure.figsize']=(9,6)
from  sklearn.linear_model import LinearRegression
#Wrapper para extraer datos de Bloomberg
import blpapiwrapper as blp

#%%#####################################################################################
#MODULO DE IMPORTACIÓN DE PRECIOS E INSUMOS: Validado Diciembre 28 2016 por Diego Ochoa
########################################################################################
"""
Importa los precios desde el API de Bloomberg. Deben entregarse las capitalizaciones bursátiles
en un diccionario con su respectivo nemo.
INPUTS:
        nemos: Listado de nemotécnicos de cada indice o ETF
        campo: cotización que se desea traer: ['PX_OPEN','PX_HIGH','PX_LOW','PX_LAST','ADJUSTED_PREV_LAST_PRICE']
        inicio: Fecha de inicio de la serie de datos 
        fin: Fecha de terminación de la serie de datos
        
OUTPUTS:
        nemos:Lista de nemotécnicos 
        precios: DataFrame de Pandas con los nemos, las fechas y los precios ajustados
        por dividendos para cada una de las especies.
        caps_out:Lista con las capitalizaciones bursátiles en el mismo orden de los nemos. 
"""
def preciosBlp(lista_nemos,frecuencia, campo, inicio, fin = dt.datetime.now()):
        
        inicio = dt.datetime.strptime(inicio, '%Y-%m-%d')
        if type(fin) is str:
            fin=dt.datetime.strptime(fin, '%Y-%m-%d')
        else:
            pass
        precios= blp.simpleHistoryRequest(lista_nemos,campo,startDate=inicio,endDate=dt.datetime.now(),periodicity=frecuencia)
        #nemos=lista_nemos
        #d={x: x for x in lista_nemos}        
        #caps_out=blp.simpleReferenceDataRequest(d,'INDX_MARKET_CAP')        
        return precios

def allianzFondos(perfil):
    perfil #['Moderado' 'Conservador' 'RFMP' 'AltaLiq','RFLP']
    unidades=pd.read_excel('FondosAllianz.xlsx',sheet_name=perfil,index_col=0)
    # Retornos logarítmicos periódicos y acumulados
    return unidades
        
# Combinación Retorno Riesgo para el potafolio...
def port_RR(W, R, C):
    return port_mean(W, R), port_var(W, C)      


#Calcula las ponderaciones ímplicitas en el comportamiento del Bmk
from sklearn.linear_model import LinearRegression
import scipy.optimize as sco #Optimización de algebra lineal

#%%##########################################################################
def getCaps(precios,bmkLabel,portafolio,limites) :
    rBmk=precios[bmkLabel].pct_change() #Retornos porcentuales
    rBmk=rBmk.dropna() #limpia NA
    lblAssets=set(precios.columns)#Etiqueta Columnas
    lblAssets.remove(bmkLabel) #Remueve la columna Benchmark de las vbles independientes
    rAssets=precios[lblAssets].pct_change() #Retornos históricos
    rAssets=rAssets.dropna()#Limpia no disponibles
    n = len(rAssets.columns)   
    W =np.ones(n)# arranca con ponderaciones equitativas
    def fitness(W,rBmk,rAssets):
        rS=abs(np.dot(rAssets,np.transpose(W))-rBmk)
        eCm=rS.mean()
        return eCm
    
    
    b_ = limites[portafolio] # limites entre 0 y 100. No apalancamiento no cortos...
    c_ = ({'type': 'eq', 'fun': lambda W: sum(W) - 1.})  # Suma de W debe ser  100%
    #Este optimizador siempre está obteniendo ponderaciones equitativas 
    mktCaps=sco.minimize(fitness, W, (rBmk, rAssets), bounds=b_,constraints=c_,method='SLSQP',options={'maxiter':100000} )
    if not mktCaps.success: raise BaseException(mktCaps.message)
    W=mktCaps.x/sum(mktCaps.x)
    return W
    
    #Este optimizador siempre está obteniendo ponderaciones equitativas , method='SLSQP'
    #mktCaps=sco.minimize(fitness, W, (rBmk, rAssets), constraints=c_, bounds=b_,method='SLSQP')
    #if not mktCaps.success: raise BaseException(mktCaps.message)
    #return mktCaps.x


#%%#####################################################################################
#MODULO DE CÁLCULOS: 
########################################################################################
# Calcula las ponderaciones de mercado, medias y varianzas a partir de los precios
#obtenidos en el módulo anterior...


def histRetCov(precios, bmkLabel):
    precios=precios.drop(bmkLabel,axis=1)
    mycols=set(precios.columns)
    rows, cols = precios.shape
    retorno=np.log(precios/precios.shift(1))
    expret=retorno.mean()
#    precios= np.matrix(precios)  # crea matriz numpy desde los precios
#    # Crea matriz de retornos históricos
#    rows, cols = precios.shape
#    retorno = np.zeros([rows, cols]) #Llena con datos aleatorios??
#    for c in range(cols):
#        for r in range(rows-1):
#            p0, p1 = precios[r, c], precios[r+1, c]
#            retorno[r, c] = (p1 / p0) - 1
#    # Calcula retorno. Crea un array vacío y lo va llenando con los promedios
#    expret = np.array([])
#    for c in range(cols):
#        expret = np.append(expret, np.mean(retorno[c]))
#    # Calcula las covarianzas usando la función cov de pandas
    covars = retorno.cov()
    expret = - 1 +(1 + expret) ** 365 # Anualiza retorno
    covars = covars * np.sqrt(252)  # Anualiza covarianza
    
    return expret.values, covars.values
    

#Implementa histRetCov asignando las salidas a dos variables R y C 
#R, C = histRetCov(precios)
#rf = 0.000000001
    
#Encapsular en una función
def backTest(W,A,Indice,grafico=False):
    """
    Recibe vectores/matrices desde Numpy o desde Pandas que contienen las ponderaciones (W) y los retornos logarítmicos
    y calcula el retorno acumulado para un portafolio con la composición descrita por W al inicio de la serie. 
    Entrega una serie de tiempo con la evolución de 1000 invertidos al inicio de la serie
    
    W: vector Fila con las ponderaciones por cada una de las alternativas de inversión (deben sumar 1)
    A: Matriz que contiene las series de tiempo de los precios en el mismo orden de colunmnas que W
    Indice: Valor base para el inicio del Backtesting
    
    """    
    logRet=np.log(A/A.shift(1))
    rn=np.cumprod(logRet+1)
    inicial=np.dot(W,np.eye(len(W)))
    pos=rn*W*Indice
    pos.iloc[0,:]=W*Indice
    pos['Estimado']=pos.sum(axis=1)
    if grafico==True:
        pos['Estimado'].plot(ylim=(pos['Estimado'].min()*0.95,pos['Estimado'].max()*1.05))
        return pos
    else:
        return pos

# Retorno medio del portafolio
def port_mean(W, R):
    return sum(R * W)

# Varianza del portafolio usando funciones dot (matrices) de pandas...
def port_var(W, C):
    return np.dot(np.dot(W, C), W)


#Optimización Media Varianza usando SciPy.opt como sco
def solve_frontera(R, C, rf,limites,portafolio):
    def fitness(W, R, C, r):
        #Para un nivel de retorno r encuentra las ponderaciones de mínima varianza
        mean, var = port_RR(W, R, C)
        penalty =100*abs(mean - r)  # Penalidad por no alcanzar el retorno del portafolio..
        return var + penalty
    frontera_mean, frontera_var, frontera_weights = [], [],[]
    n = len(R)  # Número de activos en el portafolio
    #Como acomodarlo por Asset?
    bounds=limites[portafolio]

    for r in np.linspace(0.03, max(R), num=20):  # Iteración sobre el rango de retornos en el eje Y
        W = np.ones([n]) / n  # Parte de la ponderación equitativa
        b_ = limites[portafolio] # Límites entre 0 y 50% según el portafolio ..
        c_ = ({'type': 'eq', 'fun': lambda W: sum(W) - 1.})
        optimized = sco.minimize(fitness, W, (R, C, r), method='SLSQP', constraints=c_, bounds=b_)
        if not optimized.success:
            raise BaseException(optimized.message)
        # añade un punto a la frontera eficiente [x,y] = [optimized.x, r]
        frontera_mean.append(r)
        frontera_var.append(port_var(optimized.x, C))
        frontera_weights.append(optimized.x)
    return np.array(frontera_mean), np.array(frontera_var), frontera_weights

#Optimización Media Varianza con restricciones lineales usando SciPy.opt como sco
#def solve_frontera(R, C, rf,rest):
#    def fitness(W, R, C, r):
#        #Para un nivel de retorno r encuentra las ponderaciones de mínima varianza
#        mean, var = port_RR(W, R, C)
#        penalty =100*abs(mean - r)  # Penalidad por no alcanzar el retorno del portafolio..
#        return var + penalty
#    frontera_mean, frontera_var, frontera_weights = [], [],[]
#    n = len(R)  # Número de activos en el portafolio
#    for r in np.linspace(min(R), max(R), num=20):  # Iteración sobre el rango de retornos en el eje Y
#        W = np.ones([n]) / n  # Parte de la ponderación equitativa
#        b_ = [(0, 1) for i in range(n)]
#        c_ = ({'type': 'eq', 'fun': lambda W: sum(W) - 1.},
#               rest)
#        optimized = sco.minimize(fitness, W, (R, C, r), method='SLSQP', constraints=c_, bounds=b_)
#        if not optimized.success:
#            raise BaseException(optimized.message)
#        # añade un punto a la frontera eficiente [x,y] = [optimized.x, r]
#        frontera_mean.append(r)
#        frontera_var.append(port_var(optimized.x, C))
#        frontera_weights.append(optimized.x)
#    return np.array(frontera_mean), np.array(frontera_var), frontera_weights


########################################################################

def imprime_assets(nombres, W, R, C):

        print("%-10s %6s %6s %6s %s" % ("Nombre", "Pond%", "Retorno", "Desv Est", "   Correlaciones"))
        for i in range(len(nombres)):
                print("%-10s %5.1f%% %5.1f%% %5.1f%%    " % (nombres[i], 100*W[i], 100*R[i], 100*C[i,i]**.5), end='')
                for j in range(i+1):
                        # calcula la correlación de las covarianzas
                        corr = C[i,j] / (np.sqrt(C[i,i]) * (np.sqrt(C[j,j])))
                        print("%.3f " % corr, end='')
                print()  
                
def optimiza_y_muestra(title, names, R, C, rf, portafolio,limites,color='plasma'):
        # Optimiza
        W = solve_weights(R, C, rf,limites,portafolio)
        mean, var = port_RR(W, R, C)                                             
        # Calcula portafolio tangente
        f_mean, f_var, f_weights = solve_frontera(R, C, rf,limites,portafolio)            
        # Muestra frontera Min-Var
        print(title)
        imprime_assets(names, W, R, C)
        n = len(names)
        plt.figure('FronteraEficiente')
        plt.scatter([C[i,i]**.5 for i in range(n)], R, marker='x',color=color)  
        # Dibuja los activos
        for i in range(n):                                                                              
            # Pone etiquetas
                plt.text(C[i,i]**.5, R[i], '  %s'%names[i], verticalalignment='center', color=color)
                
        plt.scatter(var**.5, mean, marker='o', color=color)  # Portafolio tangente
        plt.plot(f_var**.5, f_mean, color=color)             # Dibuja la frontera
        plt.xlabel('$\sigma$'), plt.ylabel('$r$')
        plt.grid(True)

        #Muestra los Pesos
        m = np.empty([n, len(f_weights)])
        for i in range(n):
               for j in range(m.shape[1]):
                       m[i,j] = f_weights[j][i]
        plt.figure('participaciones')
        plt.stackplot(f_mean, m)        
        return pd.DataFrame([W,R],index=['Pond_%','E(r)'],columns=names)


########################################################################## 
def solve_weights(R, C, rf,limites,portafolio):
    def fitness(W, R, C, rf):
        mean, var = port_RR(W, R, C)  # calculate mean/variance of the portfolio
        util = ((mean-rf) / np.sqrt(var))*1000  # utility = Sharpe ratio
        return 1/util  # maximize the utility, minimize its inverse value
    n = len(R)
    W = np.ones(n) # arranca con ponderacioens equitativas np.zeros([n])/n
    b_ = limites[portafolio] # Límites entre 0 y 50% según el portafolio ..
    c_ = ({'type': 'eq', 'fun': lambda W: sum(W) - 1.})  # Suma de W debe ser  100%
 
    optimized = sco.minimize(fitness, W, (R, C, rf), method='SLSQP', constraints=c_, bounds=b_)
    
    
    if not optimized.success: raise BaseException(optimized.message)
    return optimized.x


# Vincula los views de Black Litterman (Expectativas absolutas?)
def views_link_matrix(nombres, views):
    r, c = len(views), len(nombres)
    Q = [views[i][3] for i in range(r)]  # matriz de expectativas
    P = np.zeros([r, c])
    nombre_Index = dict()
    for i, n in enumerate(nombres):
        nombre_Index[n] = i
    for i, v in enumerate(views):
        nombre1, nombre2 = views[i][0], views[i][2]
        P[i, nombre_Index[nombre1]] = +1 if views[i][1] == '>' else -1
        P[i, nombre_Index[nombre2]] = -1 if views[i][1] == '>' else +1
    return np.array(Q), P


#######################################################################################
#MODULO DE CLASES:Crea una clase de objeto con las salidas de las funciones especificadas
#######################################################################################

class Result:
    def __init__(self, W, tan_mean, tan_var, front_mean, front_var):
        self.W=W
        self.tan_mean=tan_mean
        self.tan_var=tan_var
        self.front_mean=front_mean
        self.front_var=front_var
        
#Extrae la frontera 
def optimize_frontier(R, C, rf):
    W = solve_weights(R, C, rf)
    tan_mean, tan_var = port_RR(W, R, C)  # portafolio tangente
    front_mean, front_var = solve_frontera(R, C, rf)  # frontera eficiente
    #Ponderaciones, portafolio tangente, medias y varianzas , frontera eficiente media y varianza
    return Result(W, tan_mean, tan_var, front_mean, front_var)

def display_assets(names, R, C, color='black'):
    # Dibuja los activos
    n=len(names)
    scatter([C[i, i] ** .5 for i in range(n)], R, marker='x', color=color), plt.grid(True)  
    for i in range(n):#pone las etiquetas 
        text(C[i, i] ** .5, R[i], '  %s' % names[i], verticalalignment='center', color=color) 
        

def display_frontier(result, label=None, color='k'):
    text(result.tan_var ** .5, result.tan_mean, '   tangent', verticalalignment='center', color=color)
    scatter(result.tan_var ** .5, result.tan_mean, marker='o', color=color), plt.grid(True)
    # dibuja la frontera
    plot(result.front_var ** .5, result.front_mean, label=label, color=color), plt.grid(True)  
        

#%%######################################################################################
##EVALUACIÓN DE DESEMPEÑO:
#########################################################################################
#
import numpy as np
import pandas as pd


def sharpe_ratio(serie, periodos=252,rf=0.03,sonRetornos=True):#
    """
    Calcula el coeficiente de Sharpe para una serie de precios/retornos
    dada una periodicidad de los mismos y una tasa libre de riesgo
    INPUTS
    serie: Pandas DataFrame con precios o retornos
    periodos: cantidad de observaciones en 1 año
    rfTasa libre de riesgo o equivalente cierto en términos nominales anuales
    sonRetornos: Boolean que indica si se trata de retornos o precios
    """
    if sonRetornos==True:
        retornos=serie
        r=rf/periodos
        if  np.std(retornos)!= 0:
            return ((np.mean(retornos)-r) / np.std(retornos))*np.sqrt(periodos)
        else:
            return 0
    else:
        retornos=serie.pct_change(1)
        r=rf/periodos
        if  np.std(retornos)!= 0:
            return ((np.mean(retornos)-r) / np.std(retornos))*np.sqrt(periodos)
        else:
            return 0

            
def max_drawdowns(pnl):
    """
    Calcula la mayor distancia entre pico y valle de la curva de P&G
    así como la duración del Drawdown. Requiere que la serie de retorno 
    esté expresada como una serie de tiempo de pandas,

    Parametros:
    pnl - Serie de tiempo de Pandas que contiene retornos porcentuales periódicos
    .

    Retorna:
    Max drawdown, DD duration
    """

    # Calcula la curva de retorno acumulado 
    # establece la marca de agua (hwm)
    hwm = [0]

    # Crea la serie de MDD y MDDD
    idx = pnl.index
    drawdown = pd.Series(index = idx)
    duration = pd.Series(index = idx)

    # Ciclo sobre el rango del índice
    for t in range(1, len(idx)):
        hwm.append(max(hwm[t-1], pnl[t]))
        drawdown[t]= (hwm[t]-pnl[t])
        duration[t]= (0 if drawdown[t] == 0 else duration[t-1]+1)
    return drawdown, drawdown.max(), duration.max()

    
def kelly(retornos,frecuencia=365):
    rf=(1.03 **(1/(frecuencia)))-1
    if np.std(retornos)==0:
        STNR=0
    else:
        STNR=((np.mean(retornos)-rf)/np.std(retornos)**2)
    return STNR


def output_resumen_estadisticas(serie):

        """
        Crea un resumen de las estadísticas del portafolio.

        """
        retorno_total= (serie[-1]/serie[0])

        retornos =np.log(serie/serie.shift(1))

        pnl = np.cumprod(retornos+1)
        #sharpe = sharpe_ratio(retornos,periodos=252)
        sharpe = sharpe_ratio(retornos,periodos=252,sonRetornos=True)
        drawdown, max_dd, dd_duration = max_drawdowns(pnl)
        Kelly=kelly(retornos,frecuencia=1)
        
        curva_equity=pd.DataFrame(serie)

        curva_equity['Maximum DD'] = drawdown
        
        curva_equity.to_csv('estrategia.csv')

        stats = [("Retorno Total", "%0.2f%%" % ((retorno_total - 1.0) * 100.0)),

                 ("Sharpe", "%0.2f" % sharpe),

                 ("Max Drawdown", "%0.2f%%" % (max_dd * 100.0)),
                 ("Kelly","%0.2f"% Kelly),

                 ("Drawdown Duration", "%d" % dd_duration)]
        
        print(stats)
    
##Dataframe con Retornos medios y ponderaciones de equilibrio MktWght
#plt.disp(pd.DataFrame({'Retorno Anualizado': R, 'Ponderacion % (Basada en MktCap)': W}, index=nombres).T)
##Dataframe con la matriz de Varianzas y Covarianzas
#plt.disp(pd.DataFrame(C, columns=nombres, index=nombres))
##Optimización media Varianza    
#res1 = optimize_frontier(R, C, rf)
#
#display_assets(nombres, R, C, color='blue') #matplotlib? Pylab?
#display_frontier(res1, color='blue') #matplotlib? Pylab?
#plt.xlabel('Varianza $\sigma$'), plt.ylabel('Ret medio $\mu$'), plt.show()
#plt.disp(pd.DataFrame({'Pond%': res1.W}, index=nombres).T)
#
#mean, var = port_RR(W, R, C)
#
#lmb = (mean - rf) / var  # Calcula Aversión a riesgo
#Pi = np.dot(np.dot(lmb, C), W)  # Calcula retornos en exceso
#
#res2 = optimize_frontier(Pi+rf, C, rf)
#display_assets(nombres, R, C, color='red')
#display_frontier(res1, label='Frontera Retornos Historicos', color='red')
#display_assets(nombres, Pi+rf, C, color='green')
#display_frontier(res2, label='Implied returns', color='green')
#plt.xlabel('variance $\sigma$'), plt.ylabel('mean $\mu$'), plt.legend(), plt.show()
#plt.disp(pd.DataFrame({'Weight': res2.W}, index=nombres).T)
#
####Comienza Black litterman creando los views y la matriz de vinculación######
## Ver función views_link_matrix
#views = [('ISTB', '<', 'IMTB', 0.02),
#         ('ILTB', '>', 'IMTB', 0.02)]
#
#Q, P = views_link_matrix(nombres, views)
#print('Views Matrix')
#plt.disp(DataFrame({'Views':Q}))
#print('Link Matrix')
#plt.disp(DataFrame(P))
#
#
#tau = .025  # Factor de escalamiento
#
## Omega 
#omega = np.dot(np.dot(np.dot(tau, P), C), (P.T))  # 0.025 * P * C * transpose(P)
## Calcula los nuevos niveles de retorno esperado incorporando views
#sub_a = np.linalg.inv(np.dot(tau, C))
#sub_b = np.dot(np.dot((P.T),  np.linalg.inv(omega)), P)
#sub_c = np.dot( np.linalg.inv(np.dot(tau, C)), Pi)
#sub_d = np.dot(np.dot((P.T),  np.linalg.inv(omega)), Q)
#Pi_adj = np.dot( np.linalg.inv(sub_a + sub_b), (sub_c + sub_d))
#
#res3 = optimize_frontier(Pi + rf, C, rf)
#
#display_assets(nombres, Pi+rf, C, color='green')
##display_frontier(res2, label='Retorno implícito', color='green')
##display_frontier(res2, label='Retorno implícito', color='green')
#display_assets(nombres, Pi_adj+rf, C, color='blue')
##display_frontier(res3, label='Retorno implicito (+ views)', color='blue')
#plt.xlabel('var $\sigma$'), plt.ylabel('Media $\mu$'), plt.legend(), plt.show()
#plt.disp(pandas.DataFrame({'Ponderación': res2.W}, index=nombres).T)