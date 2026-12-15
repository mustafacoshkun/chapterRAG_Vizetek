# Türkçe belgelerde geri getirme: biçimbilimsel çözümleme, yoğun ve hibrit geri getirme

Bu depo, "Kurumsal Bilgi Yönetiminde Geri Getirmeli Artırılmış Üretim: Mimari Bileşenler, Değerlendirme Ölçütleri ve Türkçe Uygulamalar İçin Tasarım Kararları" başlıklı kitap bölümündeki küçük ölçekli karşılaştırmanın kodunu ve sonuçlarını içerir.

## Soru

Türkçe belgelerde BM25'i yüzey biçimle, basit kırpmayla ya da biçimbilimsel lemmayla kullanmak, yoğun geri getirme ve hibrit geri getirmeyle karşılaştırıldığında nasıl bir fark yaratır? Türkçe karakterleri olmayan (ASCII) sorgular bu farkı nasıl etkiler?

## Veri

| Derlem | Kaynak | Sürüm | Lisans | Belge / parça / sorgu |
|---|---|---|---|---|
| RAGTurk `formal_5k` (Türkçe Vikipedi) | `metunlp/ragturk` | `86d35335` | CC BY-NC-SA 4.0 | 2.790 / 24.103 / 5.579 |
| Türk mevzuatı | `CtnkyaABC/turkish-law-corpus` | `703183ad` | CC BY 4.0 | 16.001 madde / 446 sorgu |

Veri depoya konmamıştır. `scripts/download_data.sh` sabit sürümleri indirir.

## Sistemler

- `bm25_surface`: Türkçe küçük harfe çevrilmiş, kesme işaretinden sonrası atılmış yüzey biçimler.
- `bm25_trunc5`: Her sözcüğün ilk beş harfi.
- `bm25_zemberek`: Zemberek 0.17.1 ile bağlama göre seçilen çözümlemenin sözlük lemması.
- `dense_e5`: `intfloat/multilingual-e5-large` (`0dc5580a`), "query:" ve "passage:" önekleriyle.
- `dense_tre5`: `ytu-ce-cosmos/turkish-e5-large` (`02e2362d`), sorguda model kartındaki talimat önekiyle.
- `hybrid_*`: Yoğun sıralama ile BM25 sıralamasının karşılıklı sıra birleştirmesi (RRF, k = 60, her listeden ilk 100, eşit ağırlık).

BM25 parametreleri k1 = 0,9 ve b = 0,4'tür, ayarlanmamıştır.

## Ölçüt ve istatistik

Ana ölçüt nDCG@10'dur. Recall@10, Recall@50 ve MRR@10 da raporlanır. Sistem farkları eşleştirilmiş rastgeleleştirme testiyle (10.000 tur) sınanır, p değerleri Holm yöntemiyle düzeltilir. Farkların %95 güven aralıkları bootstrap ile (2.000 tur) hesaplanır.

## Klasörler

| Yol | İçerik |
|---|---|
| `src/` | Veri hazırlama, geri getirme, değerlendirme ve kontrol betikleri |
| `zemberek/src/Lemmatize.java` | Satır satır `kimlik<TAB>metin` okuyup lemma dizisi yazan program |
| `scripts/` | İndirme ve bütün koşuları yeniden üretme komutları |
| `results/ragturk`, `results/law` | Özgün sorgularla sonuçlar |
| `results/ragturk_ascii`, `results/law_ascii` | ASCII sorgularla sonuçlar ve karakter katlama denetimi |
| `results/overlap_check.json` | Sorgu ile altın parça arasındaki sözcük örtüşmesi |

Her sonuç klasöründe `pilot_summary.json` (ortalama ölçütler, kategori kırılımı, karşılaştırmalar) ve `per_query_ndcg10.npz` (sorgu başına nDCG@10) bulunur.

## Yeniden üretim

Gereksinimler: Python 3.12, Java 11 veya üstü.

```bash
pip install -r requirements.txt
scripts/download_data.sh
scripts/download_zemberek.sh
scripts/run_all.sh
```

Gömme hesapları Apple M serisi işlemcide MPS ile yapılmıştır. GPU yoksa CPU kullanılır, süre uzar. Farklı donanımda gömme değerleri küçük sayısal farklar gösterebilir.

## Sınırlar

- RAGTurk soruları dil modeliyle kaynak parçadan üretilmiştir. Mevzuat sorularının bir kısmı elle yazılmış, bir kısmı dil modeliyle üretilmiştir ve hukukçu denetiminden geçmemiştir. Kaynak parçadan üretilen sorular sözcük örtüşmesini artırabilir ve sözcük tabanlı geri getirmeyi kayırabilir.
- RAGTurk için soru üretici model kaynaklarda farklı geçmektedir. Makale gpt-oss:120B'yi, veri dosyalarının üstverisi gemini-2.5-flash'ı gösterir.
- Altın parça sayısı azdır. İşaretlenmemiş bir parçadaki doğru bilgi isabet sayılmaz.
- Hibrit birleşimde ağırlık ayarı yapılmamıştır. Yeniden sıralama ve yanıt üretimi ölçülmemiştir.

## Lisans

Kod MIT lisansıyla sunulur. Veri kümeleri kendi lisanslarına tabidir.
