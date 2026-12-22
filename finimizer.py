#!/usr/bin/env python3
"""
Finimizer — optimizador de aletas trapezoidales con OpenRocket.

Requisitos:
    Python 3.10+, JDK 17 o 21
    pip install orlab numpy scipy pandas
    python -m orlab fetch

Uso:
    python finimizer.py explorar  [archivo.ork]   muestreo del espacio de diseño
    python finimizer.py optimizar [archivo.ork]   evolución diferencial + refinamiento
    python finimizer.py completo  [archivo.ork]   explora y luego optimiza desde los mejores

El programa:
    1. Abre el .ork y encuentra el set de aletas trapezoidales y su fuselaje porta-aletas.
    2. Pide los parámetros de diseño (Enter = valor por defecto, según la IREC DTEG 2027 REV P1).
    3. Estima el tiempo de la corrida y pide confirmación.
    4. Guarda los resultados en CSV y el mejor diseño en <archivo>_finimized.ork.

Variables de diseño:
    cuerda raíz, cuerda punta, envergadura, flecha, espesor y posición de las aletas
    a lo largo del fuselaje (hasta 1 calibre desde el fondo). La punta nunca sobresale
    del final del fuselaje.
    El ángulo interior de la raíz en el borde de fuga nunca es menor que el del borde de ataque,
    y la cuerda punta es siempre menor que la raíz (como mucho el 90 %).
    La altura de cada aleta es de al menos 0.8 calibres del tubo más grande (DTEG 10.2.4).
    Restricciones opcionales de forma: cuerda punta mínima y ángulos mínimo y máximo de flecha.
"""

import os
import re
import sys
import time
import tempfile
import zipfile
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution, minimize
from scipy.stats import qmc

import orlab
from orlab import FlightDataType as T, FlightEvent as E


# =============================================================================
# 1. CONFIGURACIÓN FIJA
# =============================================================================
ARCHIVO_ORK = "or_test.ork"
INDICE_SIMULACION = 0
POBLACION_DE = 10        # multiplicador de población de la evolución diferencial
ITER_REFINAMIENTO = 60   # evaluaciones máximas del refinamiento local

# Reglas para los límites automáticos (múltiplos del diámetro D del fuselaje porta-aletas)
FACTOR_CUERDA_RAIZ = (0.8, 2.5)
FACTOR_ENVERGADURA = (0.5, 1.5)
FRACCION_TUBO_MAX = 0.9              # la cuerda raíz no supera el 90 % del largo del fuselaje
RAZON_PUNTA_MAX = 0.9                # la cuerda punta no supera el 90 % de la cuerda raíz
DESPLAZAMIENTO_MAX_CAL = 1.0         # las aletas se corren hacia adelante como máximo 1 D desde el fondo

# Espesor: no hay límite normativo; el mínimo y el máximo los ingresa el usuario (obligatorio).

# Valores de la IREC DTEG 2027 REV P1 (15 oct 2026). Verificar contra la versión vigente.
# Estabilidad en % del largo del cohete: margen (CP − CG) / largo.
DTEG_ESTAB_MIN_SUB = 7.5        # %, 10.2.1: desde el lanzamiento hasta el burnout, vuelo subsónico
DTEG_ESTAB_MIN_SUP = 10.0       # %, 10.2.1: ídem si el vuelo es supersónico en algún momento
DTEG_ESTAB_MAX_LANZ = 18.0      # %, 10.3.1: al lanzamiento
DTEG_ESTAB_MAX_VUELO = 25.0     # %, 10.3.1: durante el vuelo
DTEG_V_RIEL = 25.0              # m/s, 5.3.1
DTEG_RIEL_UNA_ETAPA = 5.18      # m (17 ft), 5.3.1
DTEG_ALTURA_ALETA_MIN_CAL = 0.8 # cal del tubo más grande, 10.2.4
DTEG_ANG_LANZ = (4.0, 8.0)      # ° desde la vertical (84° ± 2° de elevación), 10.1.1

FS_FLUTTER_DEFECTO = 1.5        # criterio propio: la DTEG 8.2.2 solo pide calcular y reportar
DEFECTO_APOGEO = 3048           # m (10 000 ft)
DEFECTO_N_EXPLORAR = 300
DEFECTO_N_GENERACIONES = 50
G0 = 9.80665                    # m/s²

# Materiales: (nombre, G en GPa). Valores aproximados: verificar con la ficha técnica.
MATERIALES = [
    ("Fibra de carbono tejida 0/90", 4.0),
    ("Fibra de carbono cuasi-isotrópica (0/±45/90)", 15.0),
    ("Fibra de vidrio tejida (G10/FR4)", 3.0),
    ("Aluminio 6061-T6", 26.0),
]
MATERIAL_DEFECTO = 1


# =============================================================================
# 2. VARIABLES GLOBALES
# =============================================================================
LIMITES = None
APOGEO_OBJETIVO = None
SUPERSONICO_PERMITIDO = False   # False: Mach < 1 es una restricción
ESTAB_MIN_SUB = None
ESTAB_MIN_SUP = DTEG_ESTAB_MIN_SUP
ESTAB_MAX_LANZ = None
ESTAB_MAX_VUELO = None
V_RIEL_MIN = None
FS_FLUTTER_MIN = None
G_MATERIAL = None
N_ALETAS = None
DESPLAZAMIENTO_MAX = 0.0   # m que las aletas pueden correrse hacia adelante (automático)
LARGO_FUSELAJE = None
DIAMETRO = None
DIAMETRO_MAX = None        # m, tubo más grande del cohete (DTEG 10.2.4)
LARGO_COHETE = None        # m, para la estabilidad en % del largo
CUERDA_PUNTA_MIN = 0.0     # m (0 = sin límite: permite aletas en pico)
FLECHA_ANG_MIN = 0.0       # grados (0 = sin límite: permite borde de ataque recto)
FLECHA_ANG_MAX = None      # grados (None = sin límite)
N_EXPLORAR = DEFECTO_N_EXPLORAR
N_GENERACIONES = DEFECTO_N_GENERACIONES

orl = None
sim = None
aletas = None
historial = []
cache = {}


# =============================================================================
# 3. LECTURA DEL COHETE Y LÍMITES
# =============================================================================
def buscar_aletas(componente):
    if componente.getClass().getSimpleName() == "TrapezoidFinSet":
        return componente
    for hijo in componente.getChildren():
        encontrado = buscar_aletas(hijo)
        if encontrado is not None:
            return encontrado
    return None


def clase_java(*nombres):
    """Devuelve la primera clase Java que exista (los paquetes cambian entre versiones)."""
    from jpype import JClass
    for nombre in nombres:
        try:
            return JClass(nombre)
        except Exception:
            continue
    return None


def diametro_maximo(componente):
    """Diámetro del tubo (BodyTube) más grande del cohete."""
    d = 0.0
    if componente.getClass().getSimpleName() == "BodyTube":
        d = 2 * componente.getOuterRadius()
    for hijo in componente.getChildren():
        d = max(d, diametro_maximo(hijo))
    return d


def calcular_limites(diametro, largo, diametro_max):
    D = diametro
    cr_max = min(FACTOR_CUERDA_RAIZ[1] * D, FRACCION_TUBO_MAX * largo)
    cr_min = min(FACTOR_CUERDA_RAIZ[0] * D, 0.5 * cr_max)
    # Altura de aleta: al menos 0.8 calibres del tubo más grande (DTEG 10.2.4)
    s_min = max(FACTOR_ENVERGADURA[0] * D, DTEG_ALTURA_ALETA_MIN_CAL * diametro_max)
    s_max = max(FACTOR_ENVERGADURA[1] * D, 1.5 * s_min)
    return [
        (cr_min, cr_max),                                        # cuerda raíz [m]
        (0.0, 1.0),                                              # fracción de cuerda punta [-]
        (s_min, s_max),                                          # envergadura (altura) [m]
        (0.0, 1.0),                                              # fracción de flecha [-]
        None,                                                    # espesor [m]: lo define el usuario
    ]


# =============================================================================
# 4. ENTRADA DEL USUARIO
# =============================================================================
def pedir_numero(mensaje, defecto=None, minimo=None, maximo=None):
    """Pide un número. Con defecto=None la respuesta es obligatoria."""
    while True:
        sufijo = f" [{defecto}]" if defecto is not None else ""
        texto = input(f"{mensaje}{sufijo}: ").strip().replace(",", ".")
        if texto == "":
            if defecto is not None:
                return defecto
            print("  Este valor es obligatorio.")
            continue
        try:
            valor = float(texto)
        except ValueError:
            print("  Ingresa un número válido.")
            continue
        if minimo is not None and valor < minimo:
            print(f"  Debe ser mayor o igual a {minimo}.")
            continue
        if maximo is not None and valor > maximo:
            print(f"  Debe ser menor o igual a {maximo}.")
            continue
        return valor


def pedir_entero(mensaje, defecto, minimo=None, maximo=None):
    """Pide un número entero (sin decimales)."""
    while True:
        texto = input(f"{mensaje} [{defecto}]: ").strip()
        if texto == "":
            return defecto
        if not re.fullmatch(r"[+-]?\d+", texto):
            print("  Ingresa un número entero, sin decimales.")
            continue
        valor = int(texto)
        if minimo is not None and valor < minimo:
            print(f"  Debe ser mayor o igual a {minimo}.")
            continue
        if maximo is not None and valor > maximo:
            print(f"  Debe ser menor o igual a {maximo}.")
            continue
        return valor


def pedir_opcional(mensaje, minimo=None, maximo=None, vacio="sin límite"):
    """Pide un número; Enter devuelve None."""
    while True:
        texto = input(f"{mensaje} [Enter = {vacio}]: ").strip().replace(",", ".")
        if texto == "":
            return None
        try:
            valor = float(texto)
        except ValueError:
            print("  Ingresa un número válido.")
            continue
        if minimo is not None and valor < minimo:
            print(f"  Debe ser mayor o igual a {minimo}.")
            continue
        if maximo is not None and valor > maximo:
            print(f"  Debe ser menor o igual a {maximo}.")
            continue
        return valor


def elegir_material():
    print("\nMaterial de las aletas:")
    for i, (nombre, g) in enumerate(MATERIALES, start=1):
        marca = "  (por defecto)" if i == MATERIAL_DEFECTO else ""
        print(f"  {i}. {nombre:<46} G = {g:5.1f} GPa{marca}")
    otro = len(MATERIALES) + 1
    print(f"  {otro}. Otro (ingresar G manualmente)")
    opcion = pedir_entero("Opción", MATERIAL_DEFECTO, minimo=1, maximo=otro)
    if opcion == otro:
        nombre = input("  Nombre del material: ").strip() or "Material personalizado"
        g = pedir_numero("  Módulo de cortante G [GPa]", 4.0, minimo=0.1)
        return nombre, g
    return MATERIALES[opcion - 1]


def revisar_dteg():
    avisos = []
    if ESTAB_MIN_SUB < DTEG_ESTAB_MIN_SUB:
        avisos.append(f"Estabilidad mínima subsónica {ESTAB_MIN_SUB} % < {DTEG_ESTAB_MIN_SUB} %: "
                      "incumple DTEG 10.2.1.")
    if SUPERSONICO_PERMITIDO and ESTAB_MIN_SUP < DTEG_ESTAB_MIN_SUP:
        avisos.append(f"Estabilidad mínima supersónica {ESTAB_MIN_SUP} % < {DTEG_ESTAB_MIN_SUP} %: "
                      "incumple DTEG 10.2.1.")
    if ESTAB_MAX_LANZ > DTEG_ESTAB_MAX_LANZ:
        avisos.append(f"Estabilidad máxima al lanzamiento {ESTAB_MAX_LANZ} % > {DTEG_ESTAB_MAX_LANZ} %: "
                      "incumple DTEG 10.3.1.")
    if ESTAB_MAX_VUELO > DTEG_ESTAB_MAX_VUELO:
        avisos.append(f"Estabilidad máxima en vuelo {ESTAB_MAX_VUELO} % > {DTEG_ESTAB_MAX_VUELO} %: "
                      "incumple DTEG 10.3.1.")
    if V_RIEL_MIN < DTEG_V_RIEL:
        avisos.append(f"Velocidad de riel {V_RIEL_MIN} < {DTEG_V_RIEL} m/s: incumple DTEG 5.3.1.")
    if avisos:
        print("\n*** AVISOS IREC DTEG ***")
        for a in avisos:
            print("  - " + a)
    else:
        print("\n  Valores dentro de los límites de la IREC DTEG.")


def revisar_simulacion():
    """Avisa si la simulación del .ork no está configurada como pide la DTEG."""
    o = sim.getOptions()
    riel = o.getLaunchRodLength()
    angulo = np.degrees(o.getLaunchRodAngle())
    viento = o.getWindSpeedAverage()
    print(f"Simulación: riel {riel:.2f} m, ángulo {angulo:.1f}° desde la vertical, viento {viento:.1f} m/s")
    print("  El riel debe ser el largo EFECTIVO: 17 ft (5.18 m) menos la distancia del botón superior "
          "al fondo del cohete (DTEG 5.3.2).")
    avisos = []
    if riel > DTEG_RIEL_UNA_ETAPA + 1e-3:
        avisos.append(f"El riel ({riel:.2f} m) es más largo que el de ESRA para una etapa "
                      f"({DTEG_RIEL_UNA_ETAPA} m; 6.4 m en dos etapas).")
    if not DTEG_ANG_LANZ[0] - 1e-6 <= angulo <= DTEG_ANG_LANZ[1] + 1e-6:
        avisos.append(f"El ángulo ({angulo:.1f}° desde la vertical) está fuera de 84° ± 2° de elevación "
                      f"({DTEG_ANG_LANZ[0]:.0f}–{DTEG_ANG_LANZ[1]:.0f}° desde la vertical, DTEG 10.1.1).")
    if viento > 0:
        avisos.append(f"La simulación tiene viento ({viento:.1f} m/s); la DTEG 10.2.3 pide evaluar la "
                      "estabilidad sin viento.")
    for a in avisos:
        print("  Aviso: " + a)


def pedir_parametros(modo):
    global APOGEO_OBJETIVO, ESTAB_MIN_SUB, ESTAB_MIN_SUP, ESTAB_MAX_LANZ, ESTAB_MAX_VUELO
    global SUPERSONICO_PERMITIDO
    global V_RIEL_MIN, FS_FLUTTER_MIN, G_MATERIAL
    global N_ALETAS, DESPLAZAMIENTO_MAX, N_EXPLORAR, N_GENERACIONES

    print("\n=== Parámetros de diseño (Enter = valor por defecto) ===")
    print("(Valores por defecto según la IREC DTEG 2027 REV P1; estabilidad en % del largo del cohete,")
    print(f" {LARGO_COHETE * 1000:.0f} mm: 1 cal ≈ {DIAMETRO_MAX / LARGO_COHETE * 100:.1f} %)")
    APOGEO_OBJETIVO = pedir_numero("Apogeo objetivo [m]", DEFECTO_APOGEO, minimo=30)
    respuesta = input("¿Se permite vuelo supersónico? [s/N]: ").strip().lower()
    SUPERSONICO_PERMITIDO = respuesta in ("s", "si", "sí", "y", "yes")
    if SUPERSONICO_PERMITIDO:
        ESTAB_MIN_SUB = pedir_numero("Estabilidad mínima hasta el burnout, vuelo subsónico [%]",
                                     DTEG_ESTAB_MIN_SUB, minimo=1.0)
        ESTAB_MIN_SUP = pedir_numero("Estabilidad mínima hasta el burnout, vuelo supersónico [%]",
                                     DTEG_ESTAB_MIN_SUP, minimo=1.0)
        estab_min = max(ESTAB_MIN_SUB, ESTAB_MIN_SUP)
    else:
        ESTAB_MIN_SUB = pedir_numero("Estabilidad mínima hasta el burnout [%]",
                                     DTEG_ESTAB_MIN_SUB, minimo=1.0)
        estab_min = ESTAB_MIN_SUB
    ESTAB_MAX_LANZ = pedir_numero("Estabilidad máxima al lanzamiento [%]",
                                  max(DTEG_ESTAB_MAX_LANZ, estab_min + 1), minimo=estab_min + 0.1)
    ESTAB_MAX_VUELO = pedir_numero("Estabilidad máxima durante el vuelo [%]",
                                   max(DTEG_ESTAB_MAX_VUELO, ESTAB_MAX_LANZ), minimo=ESTAB_MAX_LANZ)
    V_RIEL_MIN = pedir_numero("Velocidad mínima de salida del riel [m/s]", DTEG_V_RIEL, minimo=3)
    FS_FLUTTER_MIN = pedir_numero("Factor de seguridad mínimo contra flutter (criterio propio; "
                                  "la DTEG 8.2.2 solo pide reportarlo)", FS_FLUTTER_DEFECTO, minimo=1.0)
    revisar_dteg()

    # Espesor
    t_min_mm = pedir_numero("\nEspesor mínimo de las aletas [mm] (obligatorio)", minimo=0.1)
    t_max_mm = pedir_numero("Espesor máximo de las aletas [mm] (obligatorio)", minimo=t_min_mm)
    if t_max_mm == t_min_mm:
        t_max_mm = t_min_mm + 0.001   # espesor fijo (rango mínimo para el optimizador)
        print(f"  Espesor fijo en {t_min_mm} mm.")
    LIMITES[4] = (t_min_mm / 1000, t_max_mm / 1000)

    # Restricciones de forma
    global CUERDA_PUNTA_MIN, FLECHA_ANG_MIN, FLECHA_ANG_MAX
    cr_min, cr_max = LIMITES[0]
    cr_tope = FRACCION_TUBO_MAX * LARGO_FUSELAJE
    cr_max_mm = pedir_opcional("\nCuerda raíz máxima [mm]", minimo=1.0,
                               maximo=np.floor(cr_tope * 10000) / 10,
                               vacio=f"automático, {cr_max * 1000:.1f}")
    if cr_max_mm is not None:
        cr_max = cr_max_mm / 1000
        cr_min = min(FACTOR_CUERDA_RAIZ[0] * DIAMETRO, 0.5 * cr_max)
        LIMITES[0] = (cr_min, cr_max)
        try:
            largo_pestana = aletas.getTabLength()
            if largo_pestana > cr_min:
                print(f"  Aviso: la pestaña mide {largo_pestana * 1000:.1f} mm y la cuerda raíz puede "
                      f"bajar hasta {cr_min * 1000:.1f} mm; revisa la pestaña en OpenRocket.")
        except Exception:
            pass
    ct_mm = pedir_opcional("Cuerda punta mínima [mm]", minimo=0.0,
                           maximo=np.floor(RAZON_PUNTA_MAX / 1.06 * cr_max * 10000) / 10)
    CUERDA_PUNTA_MIN = (ct_mm or 0.0) / 1000
    if CUERDA_PUNTA_MIN / RAZON_PUNTA_MAX >= cr_min:   # la punta mínima debe caber bajo la razón máxima
        LIMITES[0] = (1.05 * CUERDA_PUNTA_MIN / RAZON_PUNTA_MAX, cr_max)
    # Ángulo mínimo: con la envergadura más corta, la raíz más larga tiene que alcanzar
    # s·tan(mín) + punta mínima
    s_min, s_max = LIMITES[2]
    ang_min_posible = np.degrees(np.arctan((cr_max - CUERDA_PUNTA_MIN) / s_min))
    FLECHA_ANG_MIN = pedir_opcional("Ángulo mínimo de flecha del borde de ataque [°]",
                                    minimo=0.0,
                                    maximo=np.floor(min(ang_min_posible, 85.0) * 10) / 10) or 0.0
    if FLECHA_ANG_MIN > 0:
        s_tope = (cr_max - CUERDA_PUNTA_MIN) / np.tan(np.radians(FLECHA_ANG_MIN))
        if s_tope < s_max:
            LIMITES[2] = (s_min, s_tope)
            print(f"  Envergadura máxima reducida a {s_tope * 1000:.1f} mm para que quepa ese ángulo.")
    # Ángulo máximo: con punta ≤ razón·raíz y ángulo de fuga ≥ ángulo de ataque, la raíz no puede
    # superar 2·s·tan(máx)/(1 − razón); se sube la envergadura mínima si hace falta
    tan_min = np.tan(np.radians(FLECHA_ANG_MIN))
    while True:
        FLECHA_ANG_MAX = pedir_opcional("Ángulo máximo de flecha del borde de ataque [°]",
                                        minimo=max(FLECHA_ANG_MIN, 0.0), maximo=85.0)
        if FLECHA_ANG_MAX is None:
            break
        c = 2 * np.tan(np.radians(FLECHA_ANG_MAX)) / (1 - RAZON_PUNTA_MAX)
        if c > tan_min:
            s_lo = max(LIMITES[2][0], LIMITES[0][0] / c, CUERDA_PUNTA_MIN / (c - tan_min))
            if s_lo <= LIMITES[2][1]:
                if s_lo > LIMITES[2][0]:
                    LIMITES[2] = (s_lo, LIMITES[2][1])
                    print(f"  Envergadura mínima aumentada a {s_lo * 1000:.1f} mm para que quepa ese ángulo.")
                break
        print("  Ese ángulo máximo es muy bajo para que la punta sea más corta que la raíz; usa uno mayor.")

    # Posición a lo largo del fuselaje: hasta DESPLAZAMIENTO_MAX_CAL calibres desde el fondo
    DESPLAZAMIENTO_MAX = min(LARGO_FUSELAJE, DESPLAZAMIENTO_MAX_CAL * DIAMETRO)
    LIMITES.append((0.0, 1.0))   # fracción del desplazamiento disponible

    nombre_material, g_gpa = elegir_material()
    G_MATERIAL = g_gpa * 1e9

    n_actual = int(aletas.getFinCount())
    N_ALETAS = pedir_entero("\nNúmero de aletas (3 o 4)", n_actual if n_actual in (3, 4) else 4,
                            minimo=3, maximo=4)
    aletas.setFinCount(N_ALETAS)

    # Cantidad de simulaciones
    if modo in ("explorar", "completo"):
        N_EXPLORAR = pedir_entero("\nNúmero de diseños a explorar", DEFECTO_N_EXPLORAR, minimo=5)
    if modo in ("optimizar", "completo"):
        N_GENERACIONES = pedir_entero("Número de generaciones de optimización",
                                      DEFECTO_N_GENERACIONES, minimo=1)

    material_ork = aletas.getMaterial()
    print("\nResumen:")
    print(f"  Apogeo objetivo   : {APOGEO_OBJETIVO:,.0f} m")
    if SUPERSONICO_PERMITIDO:
        print("  Vuelo             : se permite supersónico")
        print(f"  Estab. mín.       : {ESTAB_MIN_SUB} % subsónico / {ESTAB_MIN_SUP} % supersónico "
              "(lanzamiento → burnout)")
    else:
        print("  Vuelo             : subsónico (Mach < 1 es una restricción)")
        print(f"  Estab. mín.       : {ESTAB_MIN_SUB} % (lanzamiento → burnout)")
    print(f"  Estab. máx.       : {ESTAB_MAX_LANZ} % al lanzamiento / {ESTAB_MAX_VUELO} % en vuelo")
    print(f"  V salida riel mín.: {V_RIEL_MIN:.1f} m/s")
    print(f"  FS flutter mín.   : {FS_FLUTTER_MIN}")
    print(f"  Espesor           : {LIMITES[4][0] * 1000:.2f} – {LIMITES[4][1] * 1000:.2f} mm")
    print(f"  Cuerda raíz       : {LIMITES[0][0] * 1000:.1f} – {LIMITES[0][1] * 1000:.1f} mm")
    print(f"  Cuerda punta mín. : {CUERDA_PUNTA_MIN * 1000:.1f} mm"
          + ("  (sin límite)" if CUERDA_PUNTA_MIN == 0 else ""))
    print(f"  Flecha mín.       : "
          + (f"{FLECHA_ANG_MIN:.0f}°" if FLECHA_ANG_MIN > 0 else "sin límite"))
    print(f"  Flecha máx.       : "
          + (f"{FLECHA_ANG_MAX:.0f}°" if FLECHA_ANG_MAX is not None else "sin límite"))
    print(f"  Envergadura       : {LIMITES[2][0] * 1000:.1f} – {LIMITES[2][1] * 1000:.1f} mm "
          f"(mín. DTEG 10.2.4: {DTEG_ALTURA_ALETA_MIN_CAL * DIAMETRO_MAX * 1000:.1f} mm)")
    print(f"  Posición aletas   : 0 – {DESPLAZAMIENTO_MAX * 1000:.1f} mm adelante del fondo del "
          f"fuselaje ({DESPLAZAMIENTO_MAX / DIAMETRO:.2f} cal)")
    print(f"  Material (flutter): {nombre_material} (G = {g_gpa} GPa)")
    print(f"  Material en .ork  : {material_ork.getName()} "
          f"(densidad {material_ork.getDensity():.0f} kg/m³)")
    print(f"  Número de aletas  : {N_ALETAS}")
    print("  Nota: el material del .ork define la masa; el del menú, la rigidez. Deben coincidir.")


# =============================================================================
# 5. CÁLCULOS
# =============================================================================
def convertir_variables(x):
    """Vector del optimizador -> geometría real. Toda combinación es válida por construcción."""
    s = x[2]
    tan_min = np.tan(np.radians(FLECHA_ANG_MIN))
    # Raíz: con ángulo mínimo de flecha, cr ≥ s·tan(mín) + punta mínima para que la punta
    # quepa sobre el fuselaje; se reescala el rango de x[0] a [esa cota, cr máx]
    cr_lo, cr_hi = LIMITES[0]
    # y, con ángulo máximo, cr ≤ 2·s·tan(máx)/(1 − razón) para que la punta quepa bajo la razón
    cr_hi_ef = cr_hi
    if FLECHA_ANG_MAX is not None:
        cr_hi_ef = min(cr_hi, 2 * s * np.tan(np.radians(FLECHA_ANG_MAX)) / (1 - RAZON_PUNTA_MAX))
    cr_lo_ef = min(max(cr_lo, s * tan_min + CUERDA_PUNTA_MIN), cr_hi_ef)
    cr = cr_lo_ef + (x[0] - cr_lo) / (cr_hi - cr_lo) * (cr_hi_ef - cr_lo_ef)
    frac_pos = x[5]
    # Desplazamiento hacia adelante, sin que el borde de ataque de la raíz salga del fuselaje
    d = frac_pos * min(DESPLAZAMIENTO_MAX, max(LARGO_FUSELAJE - cr, 0.0))
    # Punta mínima; con ángulo máximo de flecha, además ct ≥ cr − 2·s·tan(máx) para que la
    # flecha mínima por ángulos de raíz (abajo) quepa bajo ese ángulo
    ct_min = CUERDA_PUNTA_MIN
    if FLECHA_ANG_MAX is not None:
        ct_min = max(ct_min, cr - 2 * s * np.tan(np.radians(FLECHA_ANG_MAX)))
    # Punta máxima: no supera razón·raíz y, con ángulo mínimo, la punta desplazada s·tan(mín)
    # no pasa del fuselaje
    ct_max = max(min(RAZON_PUNTA_MAX * cr, cr + d - s * tan_min), ct_min)
    ct = ct_min + x[1] * (ct_max - ct_min)
    t = x[4]
    # Flecha máxima: la punta no pasa del final del fuselaje ni del ángulo máximo
    sw_max = cr + d - ct
    if FLECHA_ANG_MAX is not None:
        sw_max = min(sw_max, s * np.tan(np.radians(FLECHA_ANG_MAX)))
    # Flecha mínima: el ángulo interior de la raíz en el borde de fuga no es menor que el del
    # borde de ataque (90° + atan((sw+ct−cr)/s) ≥ 90° − atan(sw/s)  ⇔  sw ≥ (cr − ct)/2)
    # y la flecha del borde de ataque no baja del ángulo mínimo
    sw_min = max((cr - ct) / 2, s * tan_min)
    sw = sw_min + x[3] * (sw_max - sw_min)
    return cr, ct, s, sw, t, d


def velocidad_flutter(a, P, cr, ct, s, t):
    """Velocidad de flutter (NACA TN 4197, forma de Apogee Peak of Flight #291)."""
    area = 0.5 * (cr + ct) * s
    AR = s**2 / area
    lam = ct / cr
    tc = t / cr
    denominador = 1.337 * AR**3 * P * (lam + 1) / (2 * (AR + 2) * tc**3)
    return a * np.sqrt(G_MATERIAL / denominador)


AXIAL_BOTTOM = None   # se carga en ejecutar()


def aplicar_geometria(cr, ct, s, sw, t, d):
    aletas.setRootChord(cr)
    aletas.setTipChord(ct)
    aletas.setHeight(s)
    aletas.setSweep(sw)
    aletas.setThickness(t)
    aletas.setAxialMethod(AXIAL_BOTTOM)
    aletas.setAxialOffset(-d)   # negativo = hacia adelante desde el final del fuselaje


def simular(cr, ct, s, sw, t, d):
    aplicar_geometria(cr, ct, s, sw, t, d)
    orl.run_simulation(sim)

    tipos = [T.TYPE_TIME, T.TYPE_ALTITUDE, T.TYPE_VELOCITY_TOTAL, T.TYPE_STABILITY,
             T.TYPE_REFERENCE_LENGTH, T.TYPE_MACH_NUMBER, T.TYPE_AIR_PRESSURE,
             T.TYPE_SPEED_OF_SOUND, T.TYPE_ACCELERATION_TOTAL]
    datos = orl.get_timeseries(sim, tipos)
    (tiempo, altitud, velocidad, estabilidad, referencia, mach, presion, vel_sonido,
     aceleracion) = (np.array(datos[k], dtype=float) for k in tipos)

    eventos = orl.get_events(sim)
    t_riel = float(eventos[E.LAUNCHROD][0])
    i_apogeo = int(np.nanargmax(altitud))
    indices = np.arange(len(tiempo))
    try:
        t_burnout = max(float(x) for x in eventos[E.BURNOUT])
    except Exception:
        t_burnout = float(tiempo[np.nanargmax(velocidad)])

    # Estabilidad en % del largo (DTEG 10.2–10.3): calibres × diámetro de referencia / largo
    validos = np.isfinite(estabilidad) & np.isfinite(referencia) & (indices <= i_apogeo)
    porcentaje = estabilidad * referencia / LARGO_COHETE * 100
    i_lanz = int(np.argmax(validos))   # primera muestra válida: estabilidad al lanzamiento
    hasta_burnout = validos & ((tiempo <= t_burnout) | (indices == i_lanz))
    mach_max = float(np.nanmax(mach[indices <= i_apogeo]))
    supersonico = mach_max >= 1.0

    vuelo = (tiempo >= t_riel) & (indices <= i_apogeo)
    v_flutter = velocidad_flutter(vel_sonido[vuelo], presion[vuelo], cr, ct, s, t)
    fs = v_flutter / velocidad[vuelo]
    i_critico = int(np.argmin(fs))

    return {
        "apogeo": altitud[i_apogeo],
        "v_max": np.nanmax(velocidad),
        "mach_max": mach_max,
        "a_max_g": np.nanmax(aceleracion) / G0,
        "v_riel": np.interp(t_riel, tiempo, velocidad),
        "estab_min_req": ESTAB_MIN_SUP if supersonico else ESTAB_MIN_SUB,
        "estab_lanz": porcentaje[i_lanz],
        "estab_min": np.min(porcentaje[hasta_burnout]),
        "estab_max": np.max(porcentaje[validos]),
        "estab_lanz_cal": estabilidad[i_lanz],
        "estab_min_cal": np.min(estabilidad[hasta_burnout]),
        "estab_max_cal": np.max(estabilidad[validos]),
        "estab_riel_cal": np.interp(t_riel, tiempo[validos], estabilidad[validos]),
        "v_flutter": v_flutter[i_critico],
        "fs_flutter": fs[i_critico],
    }


def calcular_penalizacion(r):
    p = 0.0
    p += max(0, (r["estab_min_req"] - r["estab_min"]) / r["estab_min_req"])
    p += max(0, (r["estab_lanz"] - ESTAB_MAX_LANZ) / ESTAB_MAX_LANZ)
    p += max(0, (r["estab_max"] - ESTAB_MAX_VUELO) / ESTAB_MAX_VUELO)
    p += max(0, (V_RIEL_MIN - r["v_riel"]) / V_RIEL_MIN)
    p += max(0, (FS_FLUTTER_MIN - r["fs_flutter"]) / FS_FLUTTER_MIN)
    if not SUPERSONICO_PERMITIDO and r["mach_max"] >= 1.0:
        p += r["mach_max"] - 1.0 + 0.01
    return p


def evaluar(x):
    x = np.clip(np.asarray(x, dtype=float), [l[0] for l in LIMITES], [l[1] for l in LIMITES])
    clave = tuple(np.round(x, 6))
    if clave in cache:
        return cache[clave]

    cr, ct, s, sw, t, d = convertir_variables(x)
    try:
        r = simular(cr, ct, s, sw, t, d)
    except Exception as e:
        print("  simulación fallida:", e)
        cache[clave] = 1e6
        return 1e6

    penalizacion = calcular_penalizacion(r)
    puntaje = abs(r["apogeo"] - APOGEO_OBJETIVO) + 1e4 * penalizacion
    fila = {"cr": cr, "ct": ct, "s": s, "sw": sw, "t": t, "d": d,
            "ang_flecha": np.degrees(np.arctan2(sw, s)), **r,
            "factible": penalizacion == 0, "penalizacion": penalizacion,
            "puntaje": puntaje, "x": x.tolist()}
    historial.append(fila)
    cache[clave] = puntaje
    print(f"  #{len(historial):4d}  apogeo={r['apogeo']:6,.0f} m  "
          f"estab={r['estab_min']:4.1f}–{r['estab_max']:4.1f} %  "
          f"Mach={r['mach_max']:.2f}  v_riel={r['v_riel']:5.1f} m/s  fs_flutter={r['fs_flutter']:.2f}  "
          f"{'OK' if fila['factible'] else '--'}")
    return puntaje


# =============================================================================
# 6. RESULTADOS
# =============================================================================
def mostrar_diseno(f, titulo="Mejor diseño"):
    print(f"\n=== {titulo} ===")
    print(f"Cuerda raíz    : {f['cr'] * 1000:.1f} mm")
    print(f"Cuerda punta   : {f['ct'] * 1000:.1f} mm ({f['ct'] / f['cr'] * 100:.0f} % de la raíz)")
    print(f"Envergadura    : {f['s'] * 1000:.1f} mm")
    print(f"Flecha         : {f['sw'] * 1000:.1f} mm ({f['ang_flecha']:.1f}°)")
    ang_ataque = 90 - f['ang_flecha']
    ang_fuga = 90 + np.degrees(np.arctan2(f['sw'] + f['ct'] - f['cr'], f['s']))
    print(f"Ángulos raíz   : ataque {ang_ataque:.1f}°, fuga {ang_fuga:.1f}°")
    print(f"Espesor        : {f['t'] * 1000:.2f} mm")
    print(f"Posición       : {f['d'] * 1000:.1f} mm adelante del final del fuselaje "
          f"({f['d'] / DIAMETRO:.2f} cal)")
    print(f"Apogeo         : {f['apogeo']:,.0f} m")
    print(f"Error apogeo   : {f['apogeo'] - APOGEO_OBJETIVO:+,.0f} m")
    regimen = "supersónico" if f["mach_max"] >= 1 else "subsónico"
    print(f"Estab. lanzam. : {f['estab_lanz']:.1f} % del largo ({f['estab_lanz_cal']:.2f} cal)")
    print(f"Estab. mínima  : {f['estab_min']:.1f} % ({f['estab_min_cal']:.2f} cal) hasta el burnout; "
          f"requerido ≥ {f['estab_min_req']:.1f} % ({regimen}, Mach máx {f['mach_max']:.2f})")
    print(f"Estab. máxima  : {f['estab_max']:.1f} % ({f['estab_max_cal']:.2f} cal)")
    print(f"Estab. riel    : {f['estab_riel_cal']:.2f} cal")
    print(f"V salida riel  : {f['v_riel']:.1f} m/s")
    print(f"V máxima       : {f['v_max']:.1f} m/s")
    print(f"Aceleración máx: {f['a_max_g']:.1f} g")
    print(f"V flutter      : {f['v_flutter']:.0f} m/s en el punto crítico (G = {G_MATERIAL / 1e9:.1f} GPa)")
    print(f"FS flutter     : {f['fs_flutter']:.2f}")


def mostrar_incumplimientos(f):
    print("\nRestricciones que incumple:")
    if f["estab_min"] < f["estab_min_req"]:
        print(f"  - Estabilidad mínima: {f['estab_min']:.1f} % (requerido ≥ {f['estab_min_req']:.1f} %)")
    if f["estab_lanz"] > ESTAB_MAX_LANZ:
        print(f"  - Estab. al lanzam. : {f['estab_lanz']:.1f} % (requerido ≤ {ESTAB_MAX_LANZ} %)")
    if f["estab_max"] > ESTAB_MAX_VUELO:
        print(f"  - Estabilidad máxima: {f['estab_max']:.1f} % (requerido ≤ {ESTAB_MAX_VUELO} %)")
    if not SUPERSONICO_PERMITIDO and f["mach_max"] >= 1.0:
        print(f"  - Mach máximo       : {f['mach_max']:.2f} (requerido < 1: vuelo subsónico)")
    if f["v_riel"] < V_RIEL_MIN:
        print(f"  - Velocidad de riel : {f['v_riel']:.1f} m/s (requerido ≥ {V_RIEL_MIN})"
              "  -> no depende de las aletas: motor, masa o largo del riel")
    if f["fs_flutter"] < FS_FLUTTER_MIN:
        print(f"  - FS flutter        : {f['fs_flutter']:.2f} (requerido ≥ {FS_FLUTTER_MIN})")


def tabla_resultados():
    tabla = pd.DataFrame(historial)
    tabla["error_apogeo"] = (tabla["apogeo"] - APOGEO_OBJETIVO).abs()
    return tabla.sort_values("puntaje")


def guardar_resultados(nombre_csv):
    if not historial:
        print("No se completó ninguna simulación.")
        return None
    tabla = tabla_resultados()
    tabla.drop(columns=["x"]).to_csv(nombre_csv, index=False)
    print(f"\nResultados guardados en {nombre_csv}")
    factibles = tabla[tabla["factible"]]
    print(f"Diseños factibles: {len(factibles)} de {len(tabla)}")

    if len(factibles) > 0:
        mejor = factibles.iloc[0]
        mostrar_diseno(mejor)
    else:
        print("Ningún diseño cumple todas las restricciones. Cuántas veces falló cada una:")
        print(f"  Estabilidad mínima : {(tabla['estab_min'] < tabla['estab_min_req']).sum()}")
        print(f"  Estab. lanzamiento : {(tabla['estab_lanz'] > ESTAB_MAX_LANZ).sum()}")
        print(f"  Estabilidad máxima : {(tabla['estab_max'] > ESTAB_MAX_VUELO).sum()}")
        print(f"  Velocidad de riel  : {(tabla['v_riel'] < V_RIEL_MIN).sum()}")
        print(f"  Flutter            : {(tabla['fs_flutter'] < FS_FLUTTER_MIN).sum()}")
        if not SUPERSONICO_PERMITIDO:
            print(f"  Supersónico        : {(tabla['mach_max'] >= 1.0).sum()}")
        mejor = tabla.sort_values(["penalizacion", "error_apogeo"]).iloc[0]
        mostrar_diseno(mejor, "Mejor diseño disponible (NO cumple todas las restricciones)")
        mostrar_incumplimientos(mejor)

    if mejor["error_apogeo"] > 0.1 * APOGEO_OBJETIVO:
        print(f"\nAVISO: el apogeo queda a {mejor['error_apogeo']:,.0f} m del objetivo (> 10 %). "
              "Probablemente no es alcanzable cambiando solo las aletas: revisa motor o masa.")
    pegadas = variables_en_limite(mejor["x"])
    if pegadas:
        print("AVISO: estas variables quedaron en el límite de su rango: " + ", ".join(pegadas)
              + ". El óptimo podría estar fuera del rango permitido.")
    return mejor


def variables_en_limite(x):
    """Variables pegadas a un límite arbitrario (los bordes de flecha, posición y
    punta/raíz son diseños válidos: recto, al ras del fuselaje, rectangular)."""
    revisar = {0: "cuerda raíz", 2: "envergadura"}
    pegadas = []
    for i, nombre in revisar.items():
        lo, hi = LIMITES[i]
        margen = 0.01 * (hi - lo)
        if x[i] <= lo + margen or x[i] >= hi - margen:
            pegadas.append(nombre)
    lo, hi = LIMITES[4]
    fijo = (hi - lo) < 1e-5   # espesor fijo: no tiene sentido avisar
    if not fijo and (x[4] <= lo + 0.01 * (hi - lo) or x[4] >= hi - 0.01 * (hi - lo)):
        pegadas.append("espesor")
    return pegadas


# =============================================================================
# 7. MODOS DE EJECUCIÓN
# =============================================================================
def muestras_lhs(n):
    minimos = [lim[0] for lim in LIMITES]
    maximos = [lim[1] for lim in LIMITES]
    return qmc.scale(qmc.LatinHypercube(d=len(LIMITES), seed=42).random(n), minimos, maximos)


def explorar():
    print(f"\nExplorando {N_EXPLORAR} diseños...")
    for x in muestras_lhs(N_EXPLORAR):
        evaluar(x)


def optimizar(poblacion_inicial="latinhypercube"):
    print(f"\nOptimizando ({N_GENERACIONES} generaciones)...")
    res = differential_evolution(evaluar, LIMITES, maxiter=N_GENERACIONES, popsize=POBLACION_DE,
                                 seed=42, init=poblacion_inicial, polish=False, tol=1e-3)
    if not res.success:
        print("\nAVISO: la optimización llegó al límite de generaciones sin converger. "
              "Considera correrla con más generaciones.")

    print(f"\nRefinando el mejor diseño (hasta {ITER_REFINAMIENTO} simulaciones)...")
    minimize(evaluar, res.x, method="Nelder-Mead", bounds=LIMITES,
             options={"maxfev": ITER_REFINAMIENTO, "xatol": 1e-4, "fatol": 0.5})


def completo():
    explorar()
    n_poblacion = POBLACION_DE * len(LIMITES)
    mejores = tabla_resultados().head(n_poblacion)
    poblacion = np.array(mejores["x"].tolist())
    if len(poblacion) < n_poblacion:   # completar con muestras nuevas si faltan
        poblacion = np.vstack([poblacion, muestras_lhs(n_poblacion - len(poblacion))])
    print(f"\nIniciando la optimización desde los {len(mejores)} mejores diseños explorados.")
    optimizar(poblacion_inicial=poblacion)


def estimar_tiempo(modo):
    """Mide una simulación y estima la duración de la corrida."""
    x0 = np.array([(lo + hi) / 2 for lo, hi in LIMITES])
    inicio = time.time()
    simular(*convertir_variables(x0))
    seg = time.time() - inicio

    n_de = POBLACION_DE * len(LIMITES) * (N_GENERACIONES + 1) + ITER_REFINAMIENTO
    n = {"explorar": N_EXPLORAR, "optimizar": n_de, "completo": N_EXPLORAR + n_de}[modo]
    texto = "como máximo " if modo != "explorar" else ""
    print(f"\n≈ {seg:.2f} s por simulación → {texto}{n:,} simulaciones, unos {n * seg / 60:.0f} min.")


def guardar_ork(documento, archivo, f):
    base, extension = os.path.splitext(archivo)
    destino = os.path.abspath(f"{base}_finimized{extension or '.ork'}")
    simular(f["cr"], f["ct"], f["s"], f["sw"], f["t"], f["d"])

    Archivo = clase_java("java.io.File")
    Saver = clase_java("info.openrocket.core.file.GeneralRocketSaver",
                       "net.sf.openrocket.file.GeneralRocketSaver")
    errores = []
    if Saver is not None:
        saver = Saver()
        intentos = [lambda: saver.save(Archivo(destino), documento)]
        if hasattr(documento, "getDefaultStorageOptions"):
            intentos.append(lambda: saver.save(Archivo(destino), documento,
                                               documento.getDefaultStorageOptions()))
        for intento in intentos:
            try:
                intento()
                print(f"\nArchivo de OpenRocket guardado: {destino}")
                if not f["factible"]:
                    print("  Ojo: este diseño NO cumple todas las restricciones.")
                return
            except Exception as e:
                errores.append(str(e))
    print("\nNo se pudo guardar el .ork automáticamente.")
    for e in errores:
        print("  ", e)
    print("Ingresa las medidas del mejor diseño a mano en OpenRocket.")


PATRON_PRESET = re.compile(rb"\s*<preset\b[^>]*/>")


def quitar_presets(archivo):
    """
    OpenRocket sin interfaz gráfica no puede cargar referencias a la base de datos de
    componentes (presets). Crea una copia temporal del .ork sin esas referencias; las
    medidas de cada componente se conservan porque el .ork también las guarda.
    Devuelve (ruta a cargar, es_temporal).
    """
    if zipfile.is_zipfile(archivo):
        with zipfile.ZipFile(archivo) as z:
            entradas = [(info, z.read(info.filename)) for info in z.infolist()]
        n = sum(len(PATRON_PRESET.findall(d)) for i, d in entradas if i.filename.endswith(".ork"))
        if n == 0:
            return archivo, False
        fd, temporal = tempfile.mkstemp(suffix=".ork")
        os.close(fd)
        with zipfile.ZipFile(temporal, "w", zipfile.ZIP_DEFLATED) as z:
            for info, datos in entradas:
                if info.filename.endswith(".ork"):
                    datos = PATRON_PRESET.sub(b"", datos)
                z.writestr(info, datos)
    else:
        with open(archivo, "rb") as f:
            datos = f.read()
        n = len(PATRON_PRESET.findall(datos))
        if n == 0:
            return archivo, False
        fd, temporal = tempfile.mkstemp(suffix=".ork")
        with os.fdopen(fd, "wb") as f:
            f.write(PATRON_PRESET.sub(b"", datos))

    print(f"Se quitaron {n} referencias a la base de datos de componentes (presets) "
          "en una copia temporal; las medidas se conservan.")
    return temporal, True


# =============================================================================
# 8. PROGRAMA PRINCIPAL
# =============================================================================
def main():
    global orl, sim, aletas, LIMITES, LARGO_FUSELAJE, AXIAL_BOTTOM

    modos = ("explorar", "optimizar", "completo")
    if len(sys.argv) < 2 or sys.argv[1] not in modos:
        print("Uso: python finimizer.py [explorar | optimizar | completo] [archivo.ork]")
        return
    modo = sys.argv[1]
    archivo = sys.argv[2] if len(sys.argv) > 2 else ARCHIVO_ORK

    if not os.path.exists(archivo):
        print(f"No existe el archivo {archivo}")
        return
    archivo_carga, es_temporal = quitar_presets(archivo)
    try:
        ejecutar(modo, archivo, archivo_carga)
    finally:
        if es_temporal:
            os.remove(archivo_carga)


def ejecutar(modo, archivo, archivo_carga):
    global orl, sim, aletas, LIMITES, LARGO_FUSELAJE, AXIAL_BOTTOM, DIAMETRO, DIAMETRO_MAX, LARGO_COHETE

    with orlab.OpenRocketInstance() as instancia:
        orl = orlab.Helper(instancia)
        documento = orl.load_doc(archivo_carga)
        sim = documento.getSimulation(INDICE_SIMULACION)

        aletas = buscar_aletas(documento.getRocket())
        if aletas is None:
            print(f"No hay un set de aletas trapezoidales en {archivo}. Agrégalo en OpenRocket.")
            return
        fuselaje = aletas.getParent()
        if not hasattr(fuselaje, "getOuterRadius"):
            print("Las aletas no están en un fuselaje porta-aletas; no se puede calcular el diámetro.")
            return

        Axial = clase_java("info.openrocket.core.rocketcomponent.position.AxialMethod",
                           "net.sf.openrocket.rocketcomponent.position.AxialMethod")
        AXIAL_BOTTOM = Axial.BOTTOM if Axial is not None else None
        if AXIAL_BOTTOM is None:
            print("Esta versión de OpenRocket no permite fijar la posición de las aletas, y sin eso no se "
                  "puede garantizar que la punta no sobresalga del fuselaje. Usa OpenRocket 24.12 o 23.09.")
            return

        diametro = 2 * fuselaje.getOuterRadius()
        DIAMETRO = diametro
        cohete = documento.getRocket()
        DIAMETRO_MAX = max(diametro_maximo(cohete), diametro)
        LARGO_COHETE = cohete.getSelectedConfiguration().getLength()
        LARGO_FUSELAJE = fuselaje.getLength()
        LIMITES = calcular_limites(diametro, LARGO_FUSELAJE, DIAMETRO_MAX)
        print(f"\nAletas encontradas: '{aletas.getName()}'")
        # La pestaña (fin tab) se toma tal cual del .ork; avisar si puede quedar más larga que la raíz
        try:
            largo_pestana = aletas.getTabLength()
            if largo_pestana > LIMITES[0][0]:
                print(f"Aviso: la pestaña mide {largo_pestana * 1000:.1f} mm y la cuerda raíz puede bajar "
                      f"hasta {LIMITES[0][0] * 1000:.1f} mm; revisa la pestaña en OpenRocket.")
        except Exception:
            pass
        print(f"Fuselaje porta-aletas: diámetro {diametro * 1000:.1f} mm, "
              f"largo {LARGO_FUSELAJE * 1000:.0f} mm")
        print(f"Cohete: largo {LARGO_COHETE * 1000:.0f} mm, tubo más grande {DIAMETRO_MAX * 1000:.1f} mm")
        revisar_simulacion()

        pedir_parametros(modo)
        estimar_tiempo(modo)
        if input("\n¿Continuar? [S/n]: ").strip().lower() == "n":
            return

        if modo == "explorar":
            explorar()
        elif modo == "optimizar":
            optimizar()
        else:
            completo()

        mejor = guardar_resultados(f"{modo}_aletas.csv")
        if mejor is not None:
            guardar_ork(documento, archivo, mejor)


if __name__ == "__main__":
    main()