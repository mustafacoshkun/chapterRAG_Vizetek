// Zemberek ile cümle bölme, biçimbilimsel çözümleme ve anlam ayrımı yaparak her satırın lemma dizisini yazar.
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import zemberek.morphology.TurkishMorphology;
import zemberek.morphology.analysis.SentenceAnalysis;
import zemberek.morphology.analysis.SentenceWordAnalysis;
import zemberek.morphology.analysis.SingleAnalysis;
import zemberek.tokenization.TurkishSentenceExtractor;

public class Lemmatize {
  public static void main(String[] args) throws Exception {
    TurkishMorphology morphology = TurkishMorphology.createWithDefaults();
    TurkishSentenceExtractor extractor = TurkishSentenceExtractor.DEFAULT;
    BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
    PrintWriter out = new PrintWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8));
    Locale tr = Locale.forLanguageTag("tr");
    String line;
    while ((line = in.readLine()) != null) {
      int tab = line.indexOf('\t');
      if (tab < 0) continue;
      String id = line.substring(0, tab);
      String text = line.substring(tab + 1);
      StringBuilder sb = new StringBuilder();
      for (String sentence : extractor.fromParagraph(text)) {
        SentenceAnalysis analysis = morphology.analyzeAndDisambiguate(sentence);
        for (SentenceWordAnalysis w : analysis) {
          SingleAnalysis best = w.getBestAnalysis();
          String token = w.getWordAnalysis().getInput();
          String lemma;
          if (best.isUnknown()) {
            int ap = token.indexOf((char)39);
            if (ap < 0) ap = token.indexOf((char)8217);
            lemma = (ap > 0 ? token.substring(0, ap) : token).toLowerCase(tr);
          } else {
            lemma = best.getDictionaryItem().lemma.toLowerCase(tr);
          }
          if (lemma.codePoints().anyMatch(Character::isLetterOrDigit)) {
            sb.append(lemma.replace(' ', '_')).append(' ');
          }
        }
      }
      out.println(id + "\t" + sb.toString().trim());
    }
    out.flush();
  }
}
