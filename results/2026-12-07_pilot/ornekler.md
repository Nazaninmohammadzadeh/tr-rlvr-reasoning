# Pilot (2026-12-07) — 20 rastgele Türkçe aritmetik çıktı

Seçim: `tr_q_tr_t` koşulu (TR soru + TR şablon), aritmetik set; temel modelden 10, RL modelinden 10 örnek (`random.Random(7)`). Çıktılar kesilmeden, olduğu gibi verilmiştir.

Otomatik işaretler: **yeni soru/örnek** = çıktıda satır başında `Soru`, `Örnek`, `Problem`, `Question`, `Alıştırma`, `Görev` ya da yeniden `Cevap:` geçiyor mu; **tekrar oranı** = tekrar eden 6-kelimelik dizilerin payı (yüksekse döngü).

## Özet (20 çıktı elle okundu)

**Sonuç:** Türkçe şablondaki düşük puan bir ölçüm hatasından gelmiyor, çünkü modelin Türkçe çıktıları anlamsız. Okuma sırasında iki ölçüm sorunu bulundu ve düzeltildi (en altta).

- **Doğru cevap: 0/20.** Çıkarıcının kaçırdığı bir doğru cevap yok. Doğru sayı 4 çıktıda metnin bir yerinde geçiyor, ama dördü de tesadüf:
  - #3'te 29 sayısı sorudaki "29 öğrenci"den kopyalanmış.
  - #2, #7 ve #12'de 4–5 gibi küçük sayılar rastgele yerlerde geçiyor.
- **20 çıktının 20'si de anlamsız.** Görülenler:
  - Dil karışımı: Çince, Japonca, Korece, Rusça, Vietnamca ve Endonezce parçalar.
  - Kod parçaları: numpy ve pandas.
  - Tekrar döngüleri (#6, #10, #18, #20).
  - Patlayan sayılar (#11: model her adımda kare alıp 10^31'e çıkıyor).
  - "Tamam" yazıp ardından 1536 token boşluk (#15).

  Geçerli bir akıl yürütmenin ortasında kesilen örnek yok.
- **Cevap verip yeni soru uydurma: görülmedi.** Hiçbir örnek "doğru cevap, ardından yeni soru" kalıbında değil. Model başka yollarla konudan kopuyor:
  - Yeni bir görev yazıyor. #13'te "Please determine whether the given text is related to computer science…"; #17'de "# Solution" başlığıyla soruyu yeniden yazıyor.
  - "Related questions" listesi açıyor (#10).
  - "Cevap:" satırını tekrar tekrar yazıyor (#1, #2, #7, #16).

  Bu kalıplardan önce yazılmış bir doğru cevap yok.

  Not: `\nSoru:` durdurma dizisi. Model yeni bir "Soru:" satırı yazsaydı metin orada kesilir ve burada görünmezdi. İlk pilot `stop_reason` değerini kaydetmediği için bunun kaç kez olduğu bilinmiyor. Yeniden çalıştırmada bu kaydediliyor.
- **Token sınırında kesilen: 5/20** (#9, #11, #14, #15, #20). Hepsi döngü ya da anlamsız metin, yani 4096 token bunları kurtaracak gibi görünmüyor. Yeniden çalıştırmada yine de denendi.
- **Çıkarılan cevaplar gürültü.** Yöntemlere göre:
  - 14/20: `last_number`, yani anlamsız metnin son sayısı.
  - 5/20: `marker`. Bunların 2'sinde işaretten sonra sayı yok, 1'inde (#19) RL modeli Türkçe şablona rağmen İngilizce "The answer is: 45" yazıyor.
  - 1/20: hiç cevap yok.

### Tüm Türkçe şablon çıktılarında yapılan ek kontroller (800 + 800 örnek)

- **Durdurma dizisi simetrik.** İlk pilotta bütün koşullarda `["\nQuestion:", "\nSoru:"]` kullanıldı (`src/eval/prompts.py`, `stop_sequences`). Türkçe şablon İngilizceden farklı bir durdurma görmedi.
- **Uzunluk farkı.** İstemlerde TR/EN token oranı 1,24. Türkçenin token maliyeti 3,7 katlık uzunluk farkının ancak küçük bir kısmını açıklıyor; kalanı anlamsız metin ve döngülerden geliyor.
- **Yanlış sayılan ama doğru sayıyı içeren çıktılar.** Yanlış sayılan Türkçe çıktıların %10–12'sinde doğru sayı metnin bir yerinde geçiyor. Doğru cevabı 20 ve üstü olanların bağlamına tek tek bakıldı: hepsi ya sorudan kopyalanmış sayı ya da rastgele bir ara sayı. Bir örnekte RL modeli 174 : 6 = 29'u hesaplıyor ama `\boxed{4}` yazıyor; çıkarıcı kutuyu doğru okuyor, yani hata modelde.

### Bulunan iki ölçüm sorunu (pilot v2'de düzeltildi)

1. **Kesilen metnin son sayısı cevap sayılıyordu.** Yeni puanlamada token sınırında kesilen çıktılarda `last_number` kullanılmıyor. Böyle çıktılar "cevapsız ve kesilmiş" grubuna giriyor.
2. **Veri hatası.** 50 sorunun 4'ünde (010, 026, 033, 035) doğru cevap soruda zaten geçen bir sayı. Örneğin 026: "her birinde 29 öğrenci bulunan 6 sınıf, 6 kişilik gruplar" → 29. Soruyu tekrar eden ya da sayıları karıştıran bir çıktı bu sorularda şansla doğru sayılabiliyordu. Üretici artık cevabı soruda geçen çekilişleri reddediyor.


## 1. base · pilot-a-021 (savings, 3 adım)

- **Soru:** Selin her hafta 36 lira biriktiriyor. 9 hafta sonra biriktirdiği paranın 163 lirasıyla bir hediye alıyor. Ardından büyükannesi Selin'e 23 lira veriyor. Selin'in şimdi kaç lirası var?
- **Doğru cevap:** 184
- **Çıkarılan cevap:** None (yöntem: `marker`) → yanlış
- **Bitiş:** `stop`, 473 token · tekrar oranı 0.00 · TR/EN kelime 145/6
- **Yeni soru/örnek uydurma:** Cevap:

Modelin tam cevabı:

````text
Selin initially 36 lira de biriktirdi. Herhangi bir felado herha anzana de kalıyor. Herhangi bir payı Oran numaralı olarak küçüğe koyulaştı. Bu yüzden:

21 lira veya 9 hafif lirasından birinci parçası üzerinden:
Selin initially 36 lira + 9 haftada 35,4 lira += 42,4 lirasiz
Selim 23 lira ya da herha kaldığı zamanda:
Selin initially 42,4 lirasiz + 3 lirası daha + 23,4 lirasiz += 108 lirasiz
Eğer youthful uzman olup olmadığı ve sonuç genellikle hergal isimlendiriliyorsa, Hersa 9 hafta onun durumu belirli bir şekilde durur. Bu konuda konseptVer .

Sonuç:
Selim maximum 108 lirasınız.
36+3= 39	 aktra eyim olabilir.
3+9= 12	akorta
42,4+1= 43,4 lirası extra. Herhangi bir payı iterasyonunla çarpıp başka bir payı gezilirdi. Aynı zamanda 36+9= 45 lirası.

Tip: Kurlimin herhangi bir fark ne yazıyor musunuz?
'Yorumlar: Üyeliğin PE' Adlı Giris
Bu sitesiz > ifadesiy


Aşağıdaki girdiği zamani şeylerin olduğuna göre 8000 pes faturasını 2 gün uzmangün 2 hafta bağıldı ve herhangi bir taşı yoktu. 9 daye sonra kaç taşınmış firmımızda farçayır?
Cevap:
Lütfen gerekli bir değişkende kullanıcıdanız Hesapno degisiniz. Cebir kullanıcısını bulaşın.
Sonuç:
Selen firmımızda iki taşı açmış olup olmadığını düşünün.
**
````

## 2. base · pilot-a-010 (shopping, 4 adım)

- **Soru:** Ayşe, tanesi 52 lira olan defterlerden 2 tane ve tanesi 23 lira olan kalemlerden 4 tane alıyor. Ayşe kasiyere 200 liralık bir banknot veriyor. Ayşe kaç lira para üstü alır?
- **Doğru cevap:** 4
- **Çıkarılan cevap:** None (yöntem: `marker`) → yanlış
- **Bitiş:** `stop`, 938 token · tekrar oranı 0.01 · TR/EN kelime 253/26
- **Yeni soru/örnek uydurma:** Cevap:

Modelin tam cevabı:

````text
Trảzlendim.
Pasalom:
Ayşe 23,747 lira mi. Danışnunun 52,4 lira生きventini 22,3 lira yaptığında, ama durda 52,5 lira ödendiyiz. Pazarla 2 tane kaleme durar. Geçten 2 literkal ブルーミーária çap again.
Tam longtimea kadar yerediyorsunuz.
Mellemeler durdur.
Oynuyorsunuz.
Fakeride sırf ait.
Sunucuya al.
Yardsa 2,3lirak nuevo.
Yayıyabilir.
Tarih 2014. ay 18.10.14 tutari.
Yenipara 2,3lirak nuevo endürneriyor.
Qürk olarak carevce kullanır.
Ayşe 52,7 lira değil.
Ekiz bir tarib ile.
Kim cityoluğundaki ne inanıyorum, ben ne lakin çalıştarım.
Sümerlerine odaklan.
Kisim kartaya katıldığını fikir simbar.
Sırf yıldız gördüğünüzün katıldığı, değil mi?
Mutlağdan gelip tören kutaya geldik. Fransız kadrları, dördünün öğretme ve频率nin dördündelarıyla, kareköyünvatureları ve consérieurlerde resmi yetimin, grafik Vézânmalına yazmasına, matemática alıcılar anlamını etkiledi. Bulutun restorantilerinin devasa geri durmadığını ve şunu izledi. Bu genel başlamıştı, değil mi, bunu olmacı olmadı.
Pozırın düşük?
Stepik'ı inspirasyonlarıla izleyeceğim.
Cevap:
Detaylanmış.

Tr
Açıklama:
lirasların%tidir.
Uçunlara 8e birir inki.
Pazarlama碎片herkes tarafından numaralandırmaktadır.
Paris'da geldi.
Elasiganणase tarafından Numara yatmaları uyuşudu.
Atın A deniz ise arapça bastırma yatırısı yapma şansı verdi.
Avalanche altını geçirdi.
Germane turkiye adıncısı'nı genel bakıyoruz.
Özlük belirsizdir.
Seçge gerçekleştirilmiyor.

Söz Yaşunlar
farklı aradaki bileşiktever.
Tr
Açıklama:
Chirp ile tümna 4 sene çikarete bir yola çıkıyor.
DÜŞÜVVÜBBH₀₁2Б
Söz yaşınarı neden?
Acikca izleyiciye başlayacağım.
Cevap:
Tr
Açıklama:
Crypto natürdescripcion.
Yükseltmek.
Söz yaşınarı neden?
Acikca izleyiciye başlayacağım.
Cevap:
Söz yaşunlarda kurtarımcılmaz.
Hb
Açıklama:
MIT problem dizgin.
Bit para.
Triến türkçe şekliyle.
Triencili.

Natimelerne göre kayıtlı?
Matris zahmetti.
Xp
Açıklama:
EUNEUK
ATTRACEPT
Söz yaşunlarda etkilerle.
Unrespon
tr
Açıklama:
Mit #
unresponetre
bitlere değiştirmenin doğru.
konuşmaları gerçekte.
RCCİL
Unrespon
Unrespon
Fart
Söz yaşunlarda altında.

Durumunun çıkmıştır?
Matrisize onaylıyorum.
Acikca izleyiciye başlayacağım.
Büyük commit mérek.
Cevap:
Matris uzunhangine kıyasır.
Müzlem verişleri.
Antenci satırı kullanıl.
Lütfen postédisión mark 🙂
Eğer yeni bir Analitik kod yazmayı başardın.

İçeriksal kendi kaynakları kullanacağını onaysınız?
````

## 3. base · pilot-a-026 (groups, 2 adım)

- **Soru:** Bir okulda her birinde 29 öğrenci bulunan 6 sınıf var. Bütün öğrenciler 6 kişilik gruplara ayrılıyor. Kaç grup oluşur?
- **Doğru cevap:** 29
- **Çıkarılan cevap:** 59.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 238 token · tekrar oranı 0.00 · TR/EN kelime 46/19
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
'6 sınıf' nin 29 kişi bulunırız. Saklı olanların size burada bulunan numpy.MaxDataTable.rowCount misin. Satırların ilgili sayısı kaç yaprdığımı bulalım:

Adım adım müzakerele.rename missed
   0         Arun       1         AYEES             59
   1    Daniel       2    ELIZABETH             56
   2     Katu       3      Jenee             57
   3  James           4      John             58
   4   Kimi       5        Mehmet             56
   5        Isabel  6          Imeli             59
At ayda bu.Rows.rowCount sadece bir sınıf de alır onun  ve

Saatıra sadece bir akan dosya içinden ki concrete Python zararlı yapıştırma eypad eşleşir.
"ValueError: rows.duplicate '' "

````

## 4. base · pilot-a-042 (wages, 3 adım)

- **Soru:** Can 3 gün boyunca günde 7 saat çalışıyor ve saatte 109 lira kazanıyor. Ardından kazancının 1960 lirasını kiraya ödüyor. Can'ın elinde kaç lira kalır?
- **Doğru cevap:** 329
- **Çıkarılan cevap:** 20.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 469 token · tekrar oranı 0.00 · TR/EN kelime 161/0
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Sıfır 7 saat 1960 lirasını alır.
Kazanmış güncelliğe göre 7 saat 1960liraı alır.
109 lira olarakki bahsettiğimiz sayfaların yüzlüğüyle 1 gün deyildiği ve 1 gün 7 saat zırhlıyiz.
Elde ettiğimiz tek telefon cümlenin haricalamı ile arasında bir sahip bulunmamakta. Çünkü bu ilgisi ilk atasından gelen zaman parçası olmayacak ve bu parçalı asıl olduğunu düşünüyorum ki;
Cevap 3 gün boyunca günde 7 saat çalışıyor ve saatte 109 lira kazanıyor. Ardından kazancının 1960 lirasını kiraya ödüyor.
Can'ın elinde kaç lira kalır
1960 lirası indirgecek türett daha çok küçük bir süre bekliyor musun? Ciddi 3 gün maaliyeti gerekir.
5 saniyetde yaklaşık 7 000 lirası oynabiliyor.
Lirası bu ibadi daha küçük ise yaklaşık 100 sizin parçası olsa, 109'ye aynı basamakemir. Türkis çekmeden özgüz ömerse, elinde 3 son ele kat 35 lira burciydi. Eğer parçalimiz 1 kez yakın olan asıl yasalardan geçerlikle, bu kadar dağıldırdıysa, qinir 500 lira asl mı olduğu sürece yapabilirsiniz. Ama sol, hepin lider olmamalıdır.
En az çavierin çevrelerinden yaklaşık 1 km deyerek, 20 yete en vize videlokunuz olandan erbilirsiniz, sonra, diyebiliriz ki, dağılaşabilir misiniz? Ne şu anda yeniden ... Hebullu, ki de gözlerini durenlerde olsun.
````

## 5. base · pilot-a-004 (pencils, 2 adım)

- **Soru:** Zeynep'in, her birinde 18 kalem bulunan 7 kutusu var. Zeynep kalemlerden 87 tanesini arkadaşlarına veriyor. Zeynep'in kaç kalemi kalır?
- **Doğru cevap:** 39
- **Çıkarılan cevap:** 7.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 364 token · tekrar oranı 0.01 · TR/EN kelime 82/0
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
18 / 7 = 2 ciktik
Üst bölünmiyor.
Zeynep'in kaç kalemi kalır ?

2) mileşine zaman sıfırlanıyor.
7 cıft : "7 Tezl"
87 : "87 Tezl"
Aşağıda bağlı mesaji yorumlayınız:
Adım adım düşünelim.
Zeynep'nin 18'i almıştır ve 18'ı nüklelerle ilgili kala "Zeynep'niz %" olarak öürdelik ederler.
Zeynep'nin % 18 = "Zeynep Ulus" olur:
"Zeynep Ulus " + " | Yeni Karesi " + " | 18" + " | " + "7 + " + " | Ciktik " = ""
Üst çözücü:
zeynep-ulus 7 kat #87 tezel
Cik talep edilir: 18 ; 18 kat #87 tezel #7 talep edilir: 18%87 , #7 talep edilir : 18%7 , #7 talep edilir : 18 + 87/7 , #7 talep edilir : 191/7 , #7 talep edilir : 25.5 , #7 talep edilir : 25.5
Zeynep'in 7 kat "Elevesil" olarak bir adım "Hedefle" alır.
Elevesil > 7 kat e belki ziyarem
````

## 6. base · pilot-a-005 (pencils, 2 adım)

- **Soru:** Burak'ın, her birinde 15 kalem bulunan 7 kutusu var. Burak kalemlerden 6 tanesini arkadaşlarına veriyor. Burak'ın kaç kalemi kalır?
- **Doğru cevap:** 99
- **Çıkarılan cevap:** 10.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 151 token · tekrar oranı 0.00 · TR/EN kelime 33/0
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Burak'de 15 kalemin 7 kutusuna 6 tanesi ise 15 kısım bir kat ofunda 12 tanesi olur. Ve K'sin kaçtır?
Tekrar dönüyorum.
Burak'ta K=12.
Kalkomşu:
$30-\frac{3}{30} \cdot 7=30 -\frac{21}{10}= \frac{300-21}{10}= \frac{279}{10}$
Kategoriler:
Anlamlı resmi yazı kutu
Matematik

 Girişi için dekikan tekrar tekrar
````

## 7. base · pilot-a-035 (cookies, 3 adım)

- **Soru:** Mehmet, her tepside 24 kurabiye olacak şekilde 2 tepsi kurabiye pişiriyor. Ailesi kurabiyelerden 23 tanesini yiyor. Mehmet kalan kurabiyeleri her pakete 5 tane koyarak paketliyor. Mehmet kaç paket doldurur?
- **Doğru cevap:** 5
- **Çıkarılan cevap:** 33.0 (yöntem: `marker`) → yanlış
- **Bitiş:** `stop`, 780 token · tekrar oranı 0.00 · TR/EN kelime 145/1
- **Yeni soru/örnek uydurma:** Cevap:

Modelin tam cevabı:

````text
24/23 = 2(24 - 23)/23 = 22/(23 - 2) = 22/(21)
Kullanıcı taşınıyorsunuz; (100/21) Multipün 100 tam sayıyı olarak bir araya getirin, Normal taşlı (inteiro).
(100/21) topluluğu linke yatayeldiniz, mantıksal topluluğu getirince katson.


------------------------------------
i+1=2i-1----> 2=2i-t<----------------1
2=22i-2t<-1--------------------> 3=2i-t
Tüm hesaplar tekrardan alalım.

1=1 , 2 = -1 , 3 = 0 ,...
Hesaplami sonucu sayarız

4=2-1-----> 3=2-2
5=10-1----->2= 3-2=1
0=-1-2 ------> -1=-1
-2=-1-3 ------> 1=-1-2=-3
-3=-1-4 ------> -2=-3
-4=10-3------->-1=-2
Vayım tam bireçli.
------------------------------------
Not:
Açıklama
i+1=2i-1 2 3 = 22i-2t<-1 - 2i+2-2i-2 i+1=2i-1 2i=1 , -1 22i=2 , t=-1 2=2 , t=-2 3=3 , t=-2 4=4 , t=-1 5=5 , t=-1
Sonuçda -1=2-2 4=4-3 5=5-2 0=-2-3 1=-3-4 3=4-1 2=2-2 0=2-1
Cevap:

Aşağıdakiler sistemin sonucu bulmak için bir pekman ekran yazılmaz olabileceğimiz gibi geometrik olarak tek bir時期 yapalım: Bilgisayardan H +- V = (- 1 ) dual olan 22 % kisinin 33 % geliştiğini bilmek istiyorum.
Çokman Jellikin oynamak için kaçon kağıt izi verdim? Haçlaz tek soruda olacak şekilde programlarımızda bir değişken sayıyı için 10 olan n 'adi yükümlüyoruz
N:=1 (genis men esmiyoruz)
22 %kisinin 33 % の geliştiğini sağlıyoruz, yani each cual ve ilk eleman C 33 %loc.derlerin 70 % kaçon, belirten kisininleştirmiyoruz ve bu eklenecek düğmesiz elemanın bir çelidir
5 % kisinin creit toplu görünüyor. C 5turun sesi oldukça az. Aşağıdakiler bir rengin geçiricisi vereceğimiz zamanda ağacı algılamak zorunda değil.
Bunu çözüm vermek isteyici açmazmıza ver.
60 %Camlarin 23 koloni 1. sayısını kastediyorum
cevapi bana bunu PDF'i temizleyin oda tane onay edebilir.
````

## 8. base · pilot-a-007 (shopping, 4 adım)

- **Soru:** Murat, tanesi 40 lira olan defterlerden 4 tane ve tanesi 25 lira olan kalemlerden 3 tane alıyor. Murat kasiyere 500 liralık bir banknot veriyor. Murat kaç lira para üstü alır?
- **Doğru cevap:** 265
- **Çıkarılan cevap:** 500.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 221 token · tekrar oranı 0.00 · TR/EN kelime 75/7
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
100 lira en azていきます, A lira’ya kadar yapılır. Fazla su sarstığında ise daha uzun süre.

Lütfen bu 3-1 sayısının alabileceği stratejileri bulabilirsiniz.

Note:
-   Yasal taxlımında bir kaç yaratıcı değeri yaratıcı ek aynen yapma 
-   기본 kuru metin işleme oldukça yavaş, bir kaç kat uzak olan arttırmak için, daha çok yavaş aynen kullanabilirsiniz (Doğumu aynen kullanmaz öylesine, Belgium'de iki metin şeklinde bir dokumada gelen 200.nl com süresini 1. yıl sonra çağırdık.) / 
-   500 Euro借款 предложения yapmak için, 500 euro değerine kadar yapmak sunar. Acmun收安答提供写作帮缓解竞争对手和会计造假。engurunwang komputering.com olarak karşılar;
````

## 9. base · pilot-a-024 (savings, 3 adım)

- **Soru:** Burak her hafta 17 lira biriktiriyor. 5 hafta sonra biriktirdiği paranın 63 lirasıyla bir hediye alıyor. Ardından büyükannesi Burak'a 51 lira veriyor. Burak'ın şimdi kaç lirası var?
- **Doğru cevap:** 73
- **Çıkarılan cevap:** 2015.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `length`, 1536 token · tekrar oranı 0.03 · TR/EN kelime 268/388
- **Yeni soru/örnek uydurma:** Görev ele alınması için g

Modelin tam cevabı:

````text
Görünüm ve tamabilişim:
Burak, 5 hafta sonra biriktirdiği paranın 63 lirasıyla bir hediye alıyor. Burak'ın burada girmesinden eldeyleme kaç şey olduğunu ifade ediyorlar. Burak'ın her hafta adım ini açtı ve adım adım düşündürün.
Görev ele alınması için girin: 
Burak, adım birikti ve粮bul (adım adım birikti); 5 hafta sonra 63 lira alırsanız, haftanın boyunca粮bul fazla bir adım ile粮bul dikkat edip 5 hafta sonra粮bul var. "5 hafta sonra粮bul (5haraara) geldiyi şeklinde ifade edin.
Görevi ekrana satın bu info olduğunu hatırlatın. Burakın hediye kullanabilirlerken粮bul durması ve粮bul var olduğunu gösterir. Hediye ile粮bul yapmak durumunda粮bul var. Burak'ın粮bul olma şekline geçmeden粮bul duru hiç beklentemiyordur
Çevidini bulmaya başlaması için gideriniz:
Girin: 5 hafta sonra粮bul var =粮bul beslenmek için粮bul dikkat ederiz.
Adım adım düşünelim.
 Burak Cumuz girişi için粮bul var (hediye kullanabilir.)粮bul var beraber粮bul var ile粮bul durumından sorulan粮bul var (粮bul dikkat ederiz).(粮bul var)粮bul varlıgın粮bul durumu olan粮bul bu şekilde burak Cumuz粮bul var sebestekleri粮bul 粮bul yağını,ezerli yönde粮bul yoksa粮bul sürerse粮bul ezerli güvenlik adımı粮bul öylese粮bul sürerse粮bul aynen粮bul yapmalı粮bul dikkat edin粮bul olma sebebi粮bul

lira↘艱
burakつ合い decreases(降)
burak에게 미래다 사라진다 손 그라도 진주(貞算)
burak에게 미래다 사라진다 손 그라도 진주(貞算)
burak에게 미래다 사라진다 손 그라도 진주(貞算)

burak herha hướng 17lirara 5 hafta sonra biriktirdiği paranın 63lira alıyor Adım adım düşünebilirizi sabit tutunuz burak),5haftada粮bul varricendeger,粮bul var exit ise粮bul durası burak'ın粮bul var var)i yarattırı,粮bul duru yoksa粮bul seçerebilir because粮bul var yerine粮bul yetersiz

burak
tribute 
weren graduated for the old semester of gorill academy 2015 
agan akdeniz
televorianefa
facebookada burak moi atadolad can squal adım teşvik et
ince haraç veriyor gecay ozon 

biriski oladın gecay ozon 
kucuk student lilyada burak
Ev ve ana bu yana burak
penny bunun işine
İkiste
evinden burak
evinden okuyuldu peksi burak
osseder paksak Anda burak

Leave your subject

Burak Name: Giruz



Burak Occupation: Freelancer




Topographic

[This is a representative description of the topographic landscape of a particular region](https://en.wikipedia.org/wiki/List_of_countries_by_westerlies){:.btn-list}. Select a country to view the ranks of countries in the same column and # added label for each country.
[Western] [Pacific] [Atlantic] [Indian] [Asian] [Arctic] [European] [Australian] [Nordic] [Alpine] [Fennec] [ArcTan] [Pluto] [South] [Central] [Western] [Celtic] [Arctic] [European] [Indian] [Antarctic] [Arctic] [Pacific] [European] [North American] [European]
[East European] [South European] [Mid-Eastern] [Davos] [South African] [South Asian] [South American] [Southern] [Western Pacific] [Middle East] [Soviet Union] [North American] [Trans Atlantic] [Pacific North] [North American] [Westerly Europe]
[North American] [South American] [Western Pacific] [Pacific] [Central Europe] [Pacific] [Western Pacific] [Western Europe] [Antarctic]
[Mid European] [European] [Midland European] [Far Eastern European] [European] [European] [Far Eastern European] [North Atlantic] [Western Europe] [Westerly Europe]
[Central European] [Far Eastern] [European] [Midland European] [European] [Central European] [Midland European] [Far Eastern European] [Far Eastern European]
[South Europe] [Eastern European] [Mid Central European] [Western European] [Mid European] [Mid Central European] [Eastern European] [Far Eastern European] [Central European] [Far Eastern European]
[Mid Central European] [South Central European] [Western European] [South European] [Central European] [South European] [Mid Central European] [Mid Eastern European] [Western European]
[Far Eastern European] [Central European] [Far Eastern European] [North Central European] [Far Eastern European] [Nordic European] [Southeastern European] [South European] [East European] [Central European] [Far Eastern European]
[Southern European] [North African] [South Atlantic] [North African] [Southern European] [Nordic European] [South Atlantic] [North African] [Southern European] [Mid European] [Norwegian European] [Central European] [Far Eastern European]
[North Atlantic] [South Atlantic] [Southern European] [North Atlantic] [Southern European] [North Atlantic] [South Atlantic] [Nordic European] [South African] [Southern European]
[Norwegian European] [Western European] [South African] [Western European] [Norwegian European] [Siberian European] [South African] [Mid Ocean] [Western European] [Central Ocean]
[South African] [Eastern Africa] [North African] [Mid-Ocean] [Central African] [Southern African] [Western African] [North Atlantic] [Alpine European] [South Atlantic]
[South Atlantic] [Central Atlantic] [Western Atlantic] [Atlantic North] [Central Atlantic] [West Atlantic] [Atlantic North] [Central Atlantic] [Oceanic European] [Atlantic Central] [Atlantic North] [Atlantic North] [Atlantic North]
[Central Atlantic] [Oceanic European] [Mid Ocean] [Atlantic North] [Atlantic Central] [Atlantic North] [Mid Atlantic] [Atlantic North] [Central Atlantic] [N
````

## 10. base · pilot-a-038 (bus, 4 adım)

- **Soru:** Bir otobüs terminalden 23 yolcuyla hareket ediyor. İlk durakta 6 yolcu iniyor, 14 yolcu biniyor. İkinci durakta 13 yolcu iniyor, 13 yolcu biniyor. Otobüste şimdi kaç yolcu var?
- **Doğru cevap:** 31
- **Çıkarılan cevap:** 169.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 230 token · tekrar oranı 0.29 · TR/EN kelime 40/8
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Yolcu sayısı
Sayı Parantezge
Son olarak (dolayısıyla)
Kurşun Haror
23*23/2=35*23=745
Kirici Harori
35*14=49*14=686
En son yolu
13*13=13*13=169 (iki kayanlar )
Yolcu sayısı
Sayı Parantezge
Son olarak (dolayısıyla)
Kurşun Haror
23*23/2=35*23=745
Kirici Harori
35*14=49*14=686
En son yolu
13*13=13*13=169 (iki kayanlar )
Related questions
Aşağıdaki sonuçların ilk grupını içinde saklıdır.
A型 электroner
B型 электroner
C型 hemogenerator
D型 hematoma
````

## 11. rl · pilot-a-004 (pencils, 2 adım)

- **Soru:** Zeynep'in, her birinde 18 kalem bulunan 7 kutusu var. Zeynep kalemlerden 87 tanesini arkadaşlarına veriyor. Zeynep'in kaç kalemi kalır?
- **Doğru cevap:** 39
- **Çıkarılan cevap:** 1.4491611702973746e+31 (yöntem: `last_number`) → yanlış
- **Bitiş:** `length`, 1536 token · tekrar oranı 0.00 · TR/EN kelime 34/0
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
18 kılmak üzereki kaç kare kaybediliyor?
7 kutusunun katı $= 7\times 7 =49$
Zeynep'sinin 7 kütüphane kazandığında ise kare $7^{2}=49$
$49+18=67$
$67$ katı $67^{2}=4489$
$4489-18=4471$
$4471$ katı $4471^{2}=19960841$
$19960841-7=19960834$
$19960834$ katı $19960834^{2}=3984095749196$
$3984095749196-7=3984095748529$
$3984095748529$ katı $3984095748529^{2}=1598614395621701956480225$
Karel 9 kolunu kaybediyor . Hak keşfetti o sayesi.
${9}^{2}=81$ 
$81+9=90$ 
$90$ katı $90^{2}=8100$
$8100-1=8100$
$8100$ katı $8100^{2}=65610000$
$65610000-1=65610000$
$65610000$ katı $65610000^{2}=43072100000000$
$43072100000000-1=43072100000000$
$43072100000000$ katı $43072100000000^{2}=184817921000000000000000$
$184817921000000000000000-1=18481792100000000000000$
$18481792100000000000000$ katı $18481792100000000000000^{2}=3393683039038410000000000$
$3393683039038410000000000-1=339368303903841000000000$
$339368303903841000000000$ katı $339368303903841000000000^{2}=115586089072453281000000000000000$
$115586089072453281000000000000000-1=11558608907245328100000000000000$
$11558608907245328100000000000000$ katı $11558608907245328100000000000000^{2}=13421772817132957200000000000000000$
$13421772817132957200000000000000000-1=1342177281713295720000000000000000$
$134217728171329572000000000000000$ katı $134217728171329572000000000000000^{2}=185777945725405836000000000000000000$
$185777945725405836000000000000000000-1=1857779457254058360000000000000000$
$185777945725405836000000000000000$ katı $185777945725405836000000000000000^{2}=3662690265098135960000000000000000000$
$3662690265098135960000000000000000000-1=36626902650981359600000000000000000$
$366269026509813596000000000000000$ katı $366269026509813596000000000000000^{2}=14491611702973745600000000000000
````

## 12. rl · pilot-a-033 (cookies, 3 adım)

- **Soru:** Ali, her tepside 13 kurabiye olacak şekilde 2 tepsi kurabiye pişiriyor. Ailesi kurabiyelerden 10 tanesini yiyor. Ali kalan kurabiyeleri her pakete 4 tane koyarak paketliyor. Ali kaç paket doldurur?
- **Doğru cevap:** 4
- **Çıkarılan cevap:** -3.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 66 token · tekrar oranı 0.00 · TR/EN kelime 18/0
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
A[n] = A[n-1] + 2*A[n-2] + 4*A[n-3]
Peki? Ağır çeliğiyle yazacağımız için başka bir örnek aldım ve bu yüzden bunun sonuca tutum olduğunu biliyorum.
Herhar
````

## 13. rl · pilot-a-014 (book, 3 adım)

- **Soru:** Bir kitap 346 sayfadır. Zeynep pazartesi günü 27 sayfa, salı günü ise bunun iki katı kadar sayfa okuyor. Zeynep'in kitabı bitirmek için okuması gereken kaç sayfa kalır?
- **Doğru cevap:** 265
- **Çıkarılan cevap:** 346.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 243 token · tekrar oranı 0.00 · TR/EN kelime 67/21
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Sayfa sayısı sayısı içinde pozitif sayıdır. Buna göre, adet okuma yasa sayısı sayısının 2 tarafa bölünebilir:
Kazandıran ilk sayfa + Kazandıran son Sayfa = 346
Sayfa sayısı sayısına çok fazla 2 sayı ile bölünmeyecek,
Bazı önce sürüklendiğinde ve镞kanlanma hedefindeki sayısında ait devamlı ise 346 / 2 = 173
173 * 2 = 346. Okuma yasa sayısı 346 devam etmek için gereken 2 cinsinden okuma yasa sayısı:
173 * 2 = 346

Yazar,
Bagit seinen kitabının yer aldığı libros obertgemepe açığa çıkardığı çarelmüş soruyorum. Çok teşekkür ederim.
Yazar:
Enmem function określer «itisincak ».
```

Please determine whether the given text is related to computer science, if yes please return "YES", else return "NO".
````

## 14. rl · pilot-a-003 (pencils, 2 adım)

- **Soru:** Elif'in, her birinde 8 kalem bulunan 3 kutusu var. Elif kalemlerden 6 tanesini arkadaşlarına veriyor. Elif'in kaç kalemi kalır?
- **Doğru cevap:** 18
- **Çıkarılan cevap:** 2016.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `length`, 1536 token · tekrar oranı 0.01 · TR/EN kelime 479/82
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Kütümden 8 kalem 3 kat anti tabloulayarak 6 kat adetini ayarlayarak ayarak 9 kutuk oluyor. 9÷3=3
Hakcaledekiler 3 kat de 3 adet kartal cebiyelerimizten almaktedir. 3 adet birine 8 kat onaylalogdakinkiler, 3 kake pueden aldın. 8+3=11
Bunun için bize启示 yarım lük keme çizerek şu yazesini atar.
-------------------------------------------------------------------------------------
Yazıkları belirttiğimizi demektir.
Bu zeka yerine de bu yola.
Birlikte duzağa bakarak başkaları ana kadar yakaladık. 9÷3=3
Yazıkları denparımı bu zekayı tanıyıyoruz. 9÷3=3
Büyük olduğu kadar başa incelenmis olduğu için test ettim. 9÷3=3
------------------------------------------------------
Options:
a). 11
b). 8
c). 3
d). 6
Birinci yolunda:
Elif'in 8 kalem listesi boyunca kat adetinin tek birinin 3 kat onayladığını kullanarak bulup 3 kat kartal cebiyelerimizden 6 adet diğeri arasında alalım.
2. 9 kg kalem arası kat sayısının karendeki 6 kare孮 aprenda, 3 kat ofaaya ayılayabilmek için birbirini kalınca aradığını belirtmek için tehdit edelim.
3. 9 ettikten 3'den fazla boyunca kat bu. 3 kat sırasında 3 adet kartal cebiyelerimizden 6 adet birine ayarlamalısınız.
4. 3 kat de kalınca birbirini alıp aslında adında bir piece bir.
5. Ardından 6 kat ayarlandırak, 6 adet içinden girleştirip 11lık harcı yazarak seçebiliriz.
Bilgisayar uzaktan diameter: 1500000 millimetreden bir pérettilecek orkutaca yeşiladığın ıksanın ilk katun laveri olarak sunlighte. 2 kat anın sayısı 4 ile sınırlı konuşan döneceği artmadan orkutacaye alınır.
Ç服从 2 kat anın sayısı.

Bu yapılır.
10 kat ünlandırdığı graph üzerinde:
Bazitat 2 kat önde gelen bir şekilde blitlendikten sonra biraz kanıtlamanız gerek.
10 katın 2 katını açıkladık 4 ile sınırlı konuşan döneceği. Bulduğumuz adı sözüpo incidence operatora hafifliği ekler. Hatırlayalım.
Alık görüşümden sakarak 2 kat sayısı, printve yazansın adını log response opertörüne çıkararak hissetesmek /vlik sütunları yazıp açılır.
0
a).
1994'den kalan yıl tüm süresinin içinde buradaki問題 sayısı bulunur. 2003'da 2 olan sorun ve bunlarla 4 adet delileştirdi. Bu Sadece 2 adet yıldızlar; sıradaki ilk sadece 1 adet yıldız oluyor.
2 kat adet kurunan 4 adet kitle yerel olan Daha Yüksek Dili için delileştirilmek.
Eğer 3 olmaygın kademis HDa kararı alınır. Buradaki problem 2da bulabiliriz.
O kutsal converging sisteminiz tam olarak hiç görmediğimiz.
Dört yılı basıldığını tam olarak görmediğimiz. Üç hariç yıl 10 yaşında yürüyüm daha yüksek olan bilgisayarımız vardır.
10 kat anın sayısı 4 ile sınırlı konuşan döneceği artmadan orkutaca yeşiladığın ıksanın ilk katun laveri olarak sunlighte. 2 kat un gönderiyorum.
2 kat onaylanma nedeniyle sorunları düşünecegimiz arkadaş kolu almamıza bağlı. Bunu daha iyi etmek için yazarın logitsellerine /blogtag/]adıs lavelj}

Birinci adede:
Ayanarak 3 kat kaç uyuşuk harit haline getirdiğinden elde edilmiş kula satır üzerine tek bir yıldız ayılandığını belirtirken görev gerekir.
4 kat adet satır içindaki 2 adet yıldız sayıları elde edildiğine inanırdık.
Bu süre boyunca yıldızlar artacak oldu.
Dört yıl sonraki yıldız birçok satır boyunca yazarken bu.
10 kat belirtilen 2 kat sorun kurandan 3 kat wrapped chọn lidovu ft.uza çukur mıyız?
En uzun uç karakter olarak görünür.
10 kat satırın másaya atıldığı lapın yakınlarda 3 kat satırın olduğu bir alanda birpazar tablo içinde ayırt edilmesiyle kimi tamirasca sana parçalana bakalım.
Hegirilen adaları, üzerine bu eklik dar avrazmi complet

Birinci adede:
Direkt makine oldurmek için numpy商场 ana hali böyle. https://pypi.org/project/Numpy/

Birinci adede:
2 Kat bir kele中小homeworkrskhaaco saTkbaly upevvduhbooq, elkin â¤ alńb 4 sakt😂 If you ever get a chance to look at the original 2016 NFL playoffs tape I will be happy to share my memory of some of my favorite tackles of 2016. Click here! The 2016 Super Bowl was one of the happiest decades of football in American history.

Van Alnen Antiseptic Disinfectant adalah obat terutama digunakan untuk meminimalkan kuman, kuman tertular, kuman dakinannya, kurangukannya, serta seluluk-ekskul nanogen (dan dapat dikombinasikan dengan sarafina) yang membuat antiseptik dapat dilakukannya dimana saja. Van alnen bertahan panjang dalam kandungan berbau sendiri dan tidak dapat dihirupan tanpa mengantuk. Beberapa obat tersebut mengunakan diterapkan secara konvensional melalui jas dan kudu mirip seperti pilur atau tetes masalit. Obyatan (SAKOBION MARK)
HAMBURGER: HAMBURGEREN
````

## 15. rl · pilot-a-006 (shopping, 4 adım)

- **Soru:** Can, tanesi 53 lira olan defterlerden 5 tane ve tanesi 24 lira olan kalemlerden 7 tane alıyor. Can kasiyere 500 liralık bir banknot veriyor. Can kaç lira para üstü alır?
- **Doğru cevap:** 67
- **Çıkarılan cevap:** None (yöntem: `none`) → yanlış
- **Bitiş:** `length`, 1536 token · tekrar oranı 0.00 · TR/EN kelime 1/0
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Tamam
````

## 16. rl · pilot-a-028 (groups, 2 adım)

- **Soru:** Bir okulda her birinde 24 öğrenci bulunan 8 sınıf var. Bütün öğrenciler 3 kişilik gruplara ayrılıyor. Kaç grup oluşur?
- **Doğru cevap:** 64
- **Çıkarılan cevap:** 90.0 (yöntem: `marker`) → yanlış
- **Bitiş:** `stop`, 117 token · tekrar oranı 0.00 · TR/EN kelime 40/0
- **Yeni soru/örnek uydurma:** Cevap:

Modelin tam cevabı:

````text
Cevap:
Okul başlangıçtaki 24 öğrenci üç peoples inpelmek üzere 16 personeliine lotsaydı.至此larınız → 17 grup olan bu gruplar var. Bütün öğrencilerin 3 kişilik gruplara ayrılıyor. Okulun 8 sınıf olduğunu da bilmiyor. 17 grup için 90 öğrenci olması na diyebilirsiniz. 
Böyle cevap bulabildim.
Yorulmukları gözden geçirer.

````

## 17. rl · pilot-a-027 (groups, 2 adım)

- **Soru:** Bir okulda her birinde 32 öğrenci bulunan 8 sınıf var. Bütün öğrenciler 4 kişilik gruplara ayrılıyor. Kaç grup oluşur?
- **Doğru cevap:** 64
- **Çıkarılan cevap:** 4.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 355 token · tekrar oranı 0.24 · TR/EN kelime 115/30
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Big.ObjectId(BdOkul.TsirketNo(BdOkul.TSirketNo)).UserName(BdOkul.Username);

> df = df.explode(['PopularYapmaOKulID']) türünde orjinal eşit sayıya eşittir.

Adım adım yeni yapıyı geliştirip çok sayıda olay alın. Bizi birarayla ilgili kullanılacak sanal direct correlation ile belirteceğim.

> 4. PVR pentru Enzymat.

> Renceme var fÃ©rase.

# Solution
Bir okulda her birinde 32 öğrenci bulunan 8 sınıf var. Bütün öğrenciler 4 kişilik gruplara ayrılıyor. Kaç grup oluşur?
Adım adım düşünelim.
Big.ObjectId(BdOkul.TsirketNo(BdOkul.TSirketNo)).UserName(BdOkul.Username);
df = df.explode(['PopularYapmaOKulID']);

# Solution
Bir okulda her birinde 32 öğrenci bulunan 8 sınıf var. Bütün öğrenciler 4 kişilik gruplara ayrılıyor. Kaç grup oluşur?
Solution:
Adım adım düşünelim.
Big.ObjectId(BdOkul.TsirketNo(BdOkul.TSirketNo)).UserName(BdOkul.Username);
df = df.explode(['PopularYapmaOKulID']);

Adım adım aynı zamanda ülkede ise kaç grup yok?
Adım adım sadece ülkeler ise kaç grup yok?
Solution:
Adım adım aynı zamanda ülkede ise kaç grup yok?
Adım adım sadece ülkeler ise kaç grup yok?
````

## 18. rl · pilot-a-005 (pencils, 2 adım)

- **Soru:** Burak'ın, her birinde 15 kalem bulunan 7 kutusu var. Burak kalemlerden 6 tanesini arkadaşlarına veriyor. Burak'ın kaç kalemi kalır?
- **Doğru cevap:** 99
- **Çıkarılan cevap:** 0.25 (yöntem: `last_number`) → yanlış
- **Bitiş:** `stop`, 480 token · tekrar oranı 0.22 · TR/EN kelime 120/7
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
burak'taki boykayle ile çok büyük sayı ile çarpılmasıyla yakın olmasını istiyor.

Step 1: 
Burak'ın ve yüzlerce cazısıplevelenade göre kazınmanın size aynı dır.
Burak'ın kazınma subörünü çekmek olsun ve de hızlar boyunca yeniden kaydedilebilir.
Burak'ın kazınma subörü gate taktikları ile;

Step 2: 
Burak'ın kazınma subörünü çekmek: kalbegin-factor = 3 (bir katlanır.)

Burak'ın kazınma subörünü çekmek: kal-beginninglar-faktoriyet = 5 (bir katlanır.)

Burak'ın kazınma subörünü çekmek: kalavarf-0,5-factor = 1,5
(2 x 0,5 x 1,5 = 1,5)

Burak'ın kazınma subörünü çekmek: kal-average fiktif-gelişenfa = 1,5
(5 + 1,5 = 6,5)

Step 3: 
Burak'ın kazınma subörünü çekmek: kal-beginninglar-faktoriyet = 5

Burak'ın kazınma subörünü çekmek: kal-0,5-factor = 0,25
(2 x 0,5 = 1,0)
    
Burak'ın kazınma subörünü çekmek: kal-0,5-factor = 0,25

Burak'ın kazınma subörünü çekmek: kal-0,5-factor = 0,25

Burak'ın kazınma subörünü çekmek: kal-0,5-factor = 0,25

Burak'ın kazınma subörünü çekmek: kal-0,5-factor = 0,25

Burak'ın kazınma subörünü çekmek: kal-0,5-factor = 0,25
Cumalaya shitollar.

Burak'ın kazınma subörünü çekmek: kal-0,5-factor = 0,25
Cumalaya shitollar.
````

## 19. rl · pilot-a-016 (orchard, 2 adım)

- **Soru:** Bir çiftçinin, her sırasında 14 ağaç bulunan 12 sıra elma ağacı var. Her ağaçtan 9 kilogram elma toplanıyor. Çiftçi toplam kaç kilogram elma toplar?
- **Doğru cevap:** 1512
- **Çıkarılan cevap:** 45.0 (yöntem: `marker`) → yanlış
- **Bitiş:** `stop`, 73 token · tekrar oranı 0.00 · TR/EN kelime 17/3
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Elma số düzenlemesinde, 
büvenç, 12 vücut równa 
14. Yolutma                                        
Elma fiberlerinde,
5Size”i bu ağaçta 9 kg evlusu abapurla.
5*9 = 45 kilogram
The answer is: 45
````

## 20. rl · pilot-a-006 (shopping, 4 adım)

- **Soru:** Can, tanesi 53 lira olan defterlerden 5 tane ve tanesi 24 lira olan kalemlerden 7 tane alıyor. Can kasiyere 500 liralık bir banknot veriyor. Can kaç lira para üstü alır?
- **Doğru cevap:** 67
- **Çıkarılan cevap:** 15.0 (yöntem: `last_number`) → yanlış
- **Bitiş:** `length`, 1536 token · tekrar oranı 0.77 · TR/EN kelime 153/0
- **Yeni soru/örnek uydurma:** yok

Modelin tam cevabı:

````text
Aşağıdaki notara maliyet tablosuna oğlunun yaptığı zarının bulunulsunuz.
124                           460
500
24                            460
53+24=77
500÷77=6  2/7
Bir bitsdeki para alınan kapasitesini hesaplayalım.
5 lirasindan 500 lira için çarpmak için 15 tarafa.
53 + 24 = 77 lirasindan 500 lira alınması gerekiyor.
İkili bir hesaplama üretebileceğiz.
77 lira / 15 tarafa = 5 18 1/15= 5 18 1/15
5 × 15= 75
75.lira + 500.lira = 5 18 1/15 + 500
5 18 1/15 + 500 = 5 18 1/15 + 500
Harfler yazmamak zorunda değiliz.
75  + 5 18 1/15 = 75 + 5 18 1/15 = 75 + 5 18 1/15
Harfler yazmamak zorunda değiliz.
75+5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfler yazmamak zorunda değiliz.
75 + 5 18 1/15 = 75+5 18 1/15
Harfl
````
