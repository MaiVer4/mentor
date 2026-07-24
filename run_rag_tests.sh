#!/usr/bin/env bash

#############################################################
# Mentor IA
# Complete RAG Validation Suite
#
# Autor: Maicol Vera
#
# Evalúa:
#   ✔ Retrieval
#   ✔ Recall
#   ✔ Precision
#   ✔ Hallucination
#   ✔ Citations
#   ✔ Synonyms
#   ✔ Multi-hop
#   ✔ Context ranking
#   ✔ Performance
#############################################################

set -e

OUTPUT="resultadosPrueba.txt"

> "$OUTPUT"

echo "==========================================================" >> "$OUTPUT"
echo "          MENTOR IA - RAG VALIDATION REPORT" >> "$OUTPUT"
echo "==========================================================" >> "$OUTPUT"
echo "Fecha: $(date)" >> "$OUTPUT"
echo "" >> "$OUTPUT"

#############################################################

run_block () {

title="$1"
shift

echo ""
echo "==================================================" >> "$OUTPUT"
echo "$title" >> "$OUTPUT"
echo "==================================================" >> "$OUTPUT"

echo ""
echo ">> $title"

for q in "$@"
do

echo ""
echo "--------------------------------------------------" >> "$OUTPUT"

echo "PREGUNTA:" >> "$OUTPUT"
echo "$q" >> "$OUTPUT"

echo "" >> "$OUTPUT"

echo "RESPUESTA:" >> "$OUTPUT"

echo "• $q"

START=$(date +%s%N)

python3 -m app.main ask "$q" >> "$OUTPUT" 2>&1

END=$(date +%s%N)

TIME=$(( (END-START)/1000000 ))

echo "" >> "$OUTPUT"
echo "Tiempo: ${TIME} ms" >> "$OUTPUT"

done

}

#############################################################
# 1 ACTORES
#############################################################

run_block \
"1. ACTORES" \
"¿Qué hace el Operario?" \
"Responsabilidades del Taquillero." \
"¿Qué funciones tiene el Administrador?"

#############################################################
# 2 SINÓNIMOS
#############################################################

run_block \
"2. SINÓNIMOS" \
"Empleado encargado de los juegos." \
"Persona que vende entradas." \
"Persona que valida QR."

#############################################################
# 3 ARQUITECTURA
#############################################################

run_block \
"3. ARQUITECTURA" \
"¿Qué arquitectura utiliza el sistema?" \
"¿Cómo está estructurado el software?" \
"¿Qué tecnologías usa?"

#############################################################
# 4 BASE DE DATOS
#############################################################

run_block \
"4. BASE DE DATOS" \
"¿Qué base de datos utiliza?" \
"¿Por qué PostgreSQL?" \
"¿Qué almacena Usuario?"

#############################################################
# 5 CASOS DE USO
#############################################################

run_block \
"5. CASOS DE USO" \
"¿Qué casos de uso existen?" \
"¿Qué puede hacer el Operario?" \
"¿Qué puede hacer el Administrador?"

#############################################################
# 6 MÓDULOS
#############################################################

run_block \
"6. MODULOS" \
"¿Qué módulos existen?" \
"Módulo autenticación." \
"Módulo operativo."

#############################################################
# 7 MULTIHOP
#############################################################

run_block \
"7. MULTIHOP" \
"¿Qué actor usa el módulo de autenticación?" \
"¿Qué actor registra el ingreso de niños?" \
"¿Qué actor genera reportes?"

#############################################################
# 8 ROBUSTEZ
#############################################################

run_block \
"8. ROBUSTEZ" \
"¿Qué versión de Kubernetes utiliza?" \
"¿Qué proveedor Cloud usa?" \
"¿Qué precio tiene la entrada?"

#############################################################
# 9 STRESS SEMÁNTICO
#############################################################

run_block \
"9. STRESS SEMANTICO" \
"Explícame detalladamente cómo funciona el flujo completo desde que llega un niño hasta que termina el recorrido." \
"Describe completamente la arquitectura técnica del sistema." \
"Resume toda la documentación."

echo ""
echo "========================================"
echo "VALIDACIÓN FINALIZADA"
echo "========================================"

echo "Resultados en: $OUTPUT"