#!/usr/bin/env bash
# Zemberek-NLP 0.17.1 ve bağımlılık jar dosyalarını indirip Lemmatize.java'yı derler.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p zemberek/lib zemberek/build
Z=https://raw.githubusercontent.com/ahmetaa/maven-repo/master/zemberek-nlp
M=https://repo1.maven.org/maven2
for m in core lang-id lm morphology tokenization; do
  curl -fsSL -o zemberek/lib/zemberek-$m-0.17.1.jar $Z/zemberek-$m/0.17.1/zemberek-$m-0.17.1.jar
done
curl -fsSL -o zemberek/lib/guava-25.1-jre.jar $M/com/google/guava/guava/25.1-jre/guava-25.1-jre.jar
curl -fsSL -o zemberek/lib/antlr4-runtime-4.7.jar $M/org/antlr/antlr4-runtime/4.7/antlr4-runtime-4.7.jar
curl -fsSL -o zemberek/lib/caffeine-2.6.2.jar $M/com/github/ben-manes/caffeine/caffeine/2.6.2/caffeine-2.6.2.jar
curl -fsSL -o zemberek/lib/protobuf-java-3.9.0.jar $M/com/google/protobuf/protobuf-java/3.9.0/protobuf-java-3.9.0.jar
javac -cp "zemberek/lib/*" -d zemberek/build zemberek/src/Lemmatize.java
