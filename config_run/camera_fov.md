# Samostatné vodorovné a svislé FOV v Genesis/Nyx

## Ovladatelný Nyx náhled pro zarovnání splatu

```bash
python config_run/main_separate.py chairman_separate/calibrate_nyx
```

Konfigurace `chairman_separate/calibrate_nyx.yaml` používá jedno prostředí
a jedno ovladatelné GLFW okno se splatem a geometrií robota a židle.
S `nyx_preview_policy.enabled: false` renderuje statickou scénu bez načítání
vah. Při zapnutém přehrávání lze celou simulaci pozastavit mezerníkem.

Klikni do okna, aby přijímalo klávesy. Držení pohybových kláves umožňuje
plynulý pohyb podle uplynulého času; mimo aktivní okno se kamera nepohybuje.

| Klávesy | Akce |
|---|---|
| W / S | Dopředu / dozadu ve směru pohledu |
| A / D | Posun doleva / doprava |
| Q / E | Otočení pohledu doleva / doprava |
| R / F | Výška nahoru / dolů ve světových souřadnicích |
| Šipky nahoru / dolů | Naklonění pohledu nahoru / dolů |
| Šipky doleva / doprava | Otočení jako Q / E |
| Shift + pohyb | Trojnásobná rychlost |
| C nebo Tab | Vnější pohled na robota (TPV) / položená kalibrační kamera |
| 1 / 2 / 3 / 4 | Přímo TPV / kalibrační kamera / kamera na hlavě / volný pohled |
| M | Numerická klávesnice ovládá kameru nebo pravítko |
| F8 | Zadání vodorovného a svislého FOV do terminálu |
| H | Návrat do počáteční polohy TPV nebo volného pohledu |
| P | Výpis aktuální polohy, směru a up vektoru |
| Mezerník | Při zapnuté policy pozastavení / pokračování celé fyziky a řízení |
| Esc nebo zavření okna | Ukončení náhledu |

TPV a volný pohled ovládají W/A/S/D, Q/E, R/F a šipky. TPV sleduje posun
robota a dovoluje současně měnit odstup i natočení pohledu.
Kamera na hlavě používá `head_link` a montáž z konfigurace
uvedené v `nyx_preview_robot_camera_config`. Pro všechny pohledy slouží jeden
Nyx senzor.

```yaml
nyx_preview_controls: true
nyx_preview_move_speed: 1.0       # m/s
nyx_preview_turn_speed: 75.0      # stupně/s
nyx_preview_robot_camera_config: chairman_separate/train_dagger
nyx_preview_robot_camera_name: camera0
```

### Položení kamery a ladění FOV

1. Zůstaň v TPV nebo přepni na volný pohled klávesou 4. Modrá krychle znázorňuje
   kameru. Červená stěna ukazuje její horní stranu a žlutá šipka směr pohledu.
   Numerická klávesnice výchozího režimu CAM
   posouvá její optický střed po světových osách stejně jako pravítko.
   Num7/1 a Num/✱ kameru natáčejí, Num+/− ji otáčí kolem optické osy,
   Ctrl zpomalí pohyb a Num0 vrátí výchozí polohu a orientaci.
2. Přepni se klávesou C z TPV nebo klávesou 2 přímo do kalibrační kamery.
   Po stisku F8 klikni do terminálu, zadej například `89.724604 63.833`
   a stiskni Enter. Pořadí je vodorovné, svislé. Prázdný Enter zadání zruší.
   Náhled během zadávání běží dál a po návratu z terminálu přijímá klávesy.
3. V režimu CAM vypíše Num5 souřadnice `pos`, `look_at`, `up` pro
   `nyx_preview_calibration_camera` i oba úhly. Pro příští spuštění zkopíruj
   souřadnice do příslušné sekce a úhly do `cameras.camera1.params` v
   `calibrate_nyx.yaml`. Kamera při startu míří vodorovně ve směru robota.
   Pro použití uložených hodnot `look_at` a `up` nastav `align_with_robot: false`.

Počáteční FOV a rozlišení výstupu určuje `calibrate_nyx.yaml`. Živá změna
upravuje projekci položené kamery a nastavení se drží do konce relace.
TPV, volný pohled, kamera na hlavě a student při přehrávání používají počáteční
FOV. Živé úhly musí být kladné a vejít se do `render_fov` (výchozí 125° H
a 115° V). Nyx vykreslí širší obraz a adaptér z něj odvodí požadovanou
projekci ve stejném výstupním rozlišení. Těsné výřezy mohou mít méně detailů.

### Přehrávání naučené policy a pauza

V `calibrate_nyx.yaml` nastav například:

```yaml
nyx_preview_policy:
  enabled: true
  type: student
  path: ./config_run/output/dagger_separate_l40_stable_v2_640x360_3/recurrent/student_model_interrupted_step_14190.pth
  checkpoint: null
  start_paused: false
```

Pro rekurentního studenta stačí hlavní `.pth`; optimizer a archiv demonstrací
se nenačítají. `type: teacher` načítá šest PPO politik, `path` pak musí ukazovat
na adresář jejich runu. `checkpoint: null` použije modely z manifestu, `final`
nebo číslo vybere konkrétní checkpoint. Například teacherův run je
`./config_run/output/ppo_models_separate/run_2026-10-14_19-21-47_chairman_separate`.
Rozhraní šesti politik se přebírá z `policies` ve zdrojovém
`nyx_preview_robot_camera_config`; případné `policies` přímo v kalibračním
configu má přednost. Standardní kontroly kompatibility checkpointu zůstávají.

Spuštění zůstává stejné jako u statické kalibrace. Mezerník v aktivním okně
zastaví **krokování celého prostředí**, nejen odesílání nových akcí. Robot,
židle, rychlosti, čas simulace a paměť GRU zůstanou zachované. Kamera, přepnutí
na robotí pohled, měřítko a náhled augmentace fungují i v pauze. Další mezerník
pokračuje z téhož stavu; žádné dohánění času stráveného v pauze. `start_paused:
true` načte model a resetuje prostředí, ale na první krok čeká na mezerník.
Titulek okna uvádí `RUNNING`/`PAUSED`, počet kroků a dokončených epizod.
Na konci epizody se prostředí automaticky resetuje stejně jako při evaluaci;
studentovi se současně vymaže paměť dokončené epizody.

Počáteční stage nastav v `calibrate_nyx.yaml` na nejvyšší úrovni přes
`eval_start_stage`. Hodnota `0` spustí běžný začátek, hodnoty `1` až `5`
vyberou snapshot z `config_run/snapshots_chair/stage_N`. Stejná volba platí
pro statický náhled i pro každý reset během přehrávání policy. Pokud snapshot
chybí, simulátor vypíše očekávanou cestu. U studenta musí být počáteční
stage nejvýše rovna cílové stage uložené v checkpointu.

Student vždy dostává obraz z robotovy optické pózy, i když se díváš volnou
kamerou. Jeden Nyx senzor se před inferencí dočasně nastaví na robota a pak se
vrátí do tvého pohledu; splat se nenačítá podruhé. Obraz se zmenší na vstupní
rozlišení uložené v checkpointu. G/V mění pouze zobrazený náhled, nikoli vstup
policy. Jeden běžící snímek náhledu provede jeden řídicí krok s původním
`decimation`/dt; pomalý render přehrávání zpomalí. Nejde o nový trénink.

Ověření 27. 11. 2026: 71 CPU testů (70 v regresní sadě a jeden doplněný test
izolace robotí/volné kamery) a osm skutečných Nyx snímků na GPU v prostředí
`metasim_backup` se studentem `student_model_interrupted_step_14190.pth`.
Čtyři pozastavené snímky zachovaly bitově shodné stavy těles, kloubové polohy
a rychlosti i paměť GRU; čas simulace se neposunul. Kamera se během pauzy
pohybovala, přepnula na robota a zobrazila augmentaci. Obnovení posunulo
fyziku i policy. Klávesové vstupy byly v GPU testu zadány programově.
Pro tuto konfiguraci použij plugin podporující `NyxCameraOptions.tone_mapper`;
lokální `roboverse_train` s novější profile API na tomto původním parametru
selhává už při sestavení kamery, nezávisle na zapnutí policy.

Nainstalované nativní GUI Nyxu neposkytuje Python callbacky pro vlastní
klávesy. Proto je při `nyx_preview_controls: true` použité vlastní GLFW okno
s přesným RGB výstupem Nyx kamery a `open_nyx_window: false`, aby se neotevírala
dvě různá okna. Vyžaduje `glfw` a `PyOpenGL` (součást zdejšího prostředí).
Pokud chceš původní nativní GUI bez našeho ovládání, nastav
`nyx_preview_controls: false` a `open_nyx_window: true` pod kamerou.

Ověření 23. 11. 2026: prošlo 31 testů náhledu, kamerových transformací,
renderovacího adaptéru a původní pipeline. GPU test vykreslil šest snímků
1280×720 při pohybu, přepnutí na robota, návratu a resetu. Robotí póza
souhlasila s výpočtem Nyx adaptéru s tolerancí 1e-5; návrat obnovil volnou
pózu s tolerancí 1e-8. RGB přečtené z OpenGL okna odpovídalo výstupu Nyxu
pixelově přesně. Vstupy GPU testu byly zadány programově; klávesové mapování
a práce s focusem jsou pokryté samostatnými testy.

Přepínač původního nativního GUI existuje i v běžných train/eval konfiguracích, pod kamerou:

```yaml
cameras:
  camera1:
    type: NyxGaussianSplatCameraCfg
    params:
      open_nyx_window: true    # false = vypnout nativní okno
      render_sim_geometry: true
```

`headless: true` vypíná samostatné okno Genesis rasterizeru; Nyx okno řídí
výhradně `open_nyx_window`; ovladatelné okno řídí `nyx_preview_controls`.
Náhled vyžaduje funkční GPU a grafickou relaci
(například místní desktop nebo VNC); samotný headless Slurm job okno na
přihlašovacím počítači neotevře. Kamera se musí pravidelně číst, aby Nyx
obsluhoval okno; kalibrační režim to zajišťuje i při stojící fyzice.

Pro registraci upravuj v kalibračním YAML:

- `gaussian_position`: posun v souřadnicích Genesis (Z nahoru);
- `gaussian_rotation_xyzw`: rotaci splatu jako quaternion XYZW;
- `gaussian_scale`: měřítko, typicky stejné ve všech třech osách.

### Skrýt simulovanou podlahu a ponechat kolize

V kalibračním configu i dodaných separate DAgger train/eval konfiguracích je:

```yaml
render_ground: false
```

Jde o parametr na nejvyšší úrovni YAML, vedle `headless`. Genesis vytvoří
rovinu s `visualization=False, collision=True`: robot a židle se o ni dál
fyzicky opírají, ale její síť se neexportuje do Nyxu. Obraz podlahy pak
pochází pouze z Gaussian splatu. Robot, židle a měřicí kvádr zůstávají
viditelní (`render_sim_geometry: true`). Skrytí platí i pro Genesis viewer.
`render_ground: true` síť podlahy znovu zobrazí; mimo tyto konfigurace
zůstává výchozí `true`. Nastavení nyní používá builder `main_separate.py`
a backend Genesis; ostatní backendy se tímto parametrem nemění.

Po změně restartuj scénu. Již uložené obrázky v demonstračním archivu se
zpětně nezmění. Viditelnost neřeší rozdíl výšky mezi kolizní rovinou a
rekonstruovanou podlahou: ten je potřeba doladit registrací splatu.

GPU ověření: skrytá rovina měla 0 vizuálních a 1 kolizní geometrii, nebyla
v seznamu instancí exportovaných do Nyxu. Po 29 fyzikálních krocích bylo
naměřeno 8 kontaktů robota s touto rovinou a nenulová svislá kontaktní síla.
Sada náhledu, měřidla, renderovacího adaptéru a pipeline prošla 39 testy.

### Měřicí kvádr a numerická klávesnice

Kalibrační konfigurace má zapnuté `nyx_ruler.enabled: true` a začíná s pravítkem
skrytým. Přepni numerickou klávesnici na RULER klávesou M a zobraz ho
klávesou NumDecimal. V Nyx scéně
je skutečná 3D tyč (bez kolizí) o výchozích rozměrech **1 m × 2 cm × 2 cm**.
Její podélná osa je lokální X. Červený střed značky A je začátek, modrý střed
B konec; měřená délka je vzdálenost **středů** těchto značek, nikoli jejich
vnějších okrajů. Při změně délky A zůstává na místě. Tyč je vidět i při
přepnutí do kamery robota a podléhá skutečné perspektivě a zakrytí v Nyxu.
Kalibrační světlo umožňuje rozeznat barvy simulovaných objektů; tréninkové
scény toto světlo ani měřidlo nepřidávají.

Klikni do okna a zapni Num Lock. V režimu RULER ovládá numerická klávesnice měřidlo:

| Numerické klávesy | Akce |
|---|---|
| 4 / 6 | Posun v ose světa X − / + |
| 2 / 8 | Posun v ose světa Y − / + |
| 3 / 9 | Posun v ose světa Z − / + |
| 7 / 1 | Otočení kolem světové osy Z + / − |
| `/` / `*` | Otočení kolem světové osy Y + / − |
| `+` / `−` | Délka + / − 1 cm; funguje i opakování při držení |
| Ctrl + ovládání měřidla | Jemný posun/rotace; změna délky po 1 mm |
| Enter | Uložit aktuální délku jako známou skutečnou délku |
| 5 | Vypsat a uložit měření a doporučenou transformaci |
| 0 | Reset polohy, rotace, délky, reference i viditelnosti měřidla |
| Desetinná tečka | Skrýt / zobrazit měřidlo |

Délka `L`, uložená skutečná délka `ref` a korekce `k` jsou v titulku okna.
Výchozí rozsah tyče je 1 mm až 10 m, rozlišení délky 1 mm. Rozlišení nástroje
není záruka přesnosti vizuálního měření. Nyx neumí měnit rozměry rigidního
meshe za běhu; tyč je proto složená ze souvislých pevných dílů. Jejich
přesouváním se změní délka skutečné geometrie bez restartování scény.

Postup pro získání měřítka:

1. Změř objekt v realitě. Nastav tyč na tuto délku a stiskni NumEnter,
   nebo vyplň `nyx_ruler.reference_length_m` v YAML před spuštěním.
2. Přesuň a natoč tyč na odpovídající objekt ve splatu. Umísti A na jeden
   konec a změň délku tak, aby B odpovídal druhému konci. Uložená reference
   se při těchto změnách nepřepisuje.
3. Ověř hloubku i konce z několika pohledů. Shoda v jediném 2D snímku nestačí:
   tyč blíž ke kameře může zdánlivě odpovídat většímu vzdálenému objektu.
4. Stiskni Num5. JSON se uloží do
   `config_run/output/nyx_calibration/measurement.json`; doporučené YAML
   hodnoty se také vypíšou do terminálu.

Výpočet je `k = skutečná_délka / naměřená_délka` a
`nové_gaussian_scale = současné_gaussian_scale × k`. Například skutečný
1 m při naměřených 1,25 m a původním měřítku `[4,4,4]` dává `[3.2,3.2,3.2]`.
Report obsahuje i doporučený `gaussian_position`, který při této korekci
zachová bod A na místě. Je to volba kotvy, nikoli automatický důkaz správného
zarovnání s realitou. Hodnoty přenes do YAML a restartuj náhled; měření samo
konfiguraci nepřepisuje.

`nyx_ruler` v YAML umožňuje změnit počáteční `size_m`, `position`,
`rotation_deg` (XYZ stupně), `reference_length_m`, `max_length_m`,
rychlosti, krok délky, kalibrační světlo a cestu reportu. Délky/rozsah/krok
musí být násobky 1 mm; maximální podporovaný rozsah je 20 m.

Měřidlo prošlo spolu s náhledem a původní pipeline 37 testy. GPU zkouška
vykreslila devět snímků včetně změn délky 1 → 1,5 → 2 m, přesunu, skrytí,
resetu a přepnutí na robotí pohled. Rozměry skutečných vizuálních vrcholů
souhlasily s nastavenou délkou a průřezem 0,02 × 0,02 m s tolerancí 1e-4 m.
Ověřeno bylo i uložení JSON a korekce měřítka 4 → 3 pro referenci 1,5 m
a měřenou délku 2 m. Ovládání GPU zkoušky bylo zadáno programově.

Po každé změně splat transformace náhled znovu spusť: Nyx tyto parametry
načítá při `scene.build()`, nikoli živě z YAML. Nativní okno samo není
editor splat transformací. `pos` a `look_at` volné kamery slouží pouze
k inspekci; její změnou nekompenzuj špatnou registraci splatu.
Ověř zarovnání z více pohledů. Výsledné tři `gaussian_*` hodnoty přenes
i do příslušných train/eval konfigurací. Splat poskytuje obraz, kolize
nadále určuje geometrie simulace.

`nyx_preview_fps` je horní limit frekvence obnovování (výchozí 30), nikoli
garantovaná rychlost renderu. `nyx_preview_max_frames: 0` znamená neomezený
náhled; kladný počet snímků slouží pro krátké ověření.

Oficiální dokumentace: [nativní okno](https://genesis-embodied-ai.github.io/genesis-nyx/latest/api_reference/generated/gs_nyx_plugin.nyx_renderer.NyxPyRenderer.__init__.html),
[renderování při čtení kamery](https://genesis-embodied-ai.github.io/genesis-nyx/latest/user_guide/advanced/sensor_lifecycle.html),
[omezení změn umístění splatu](https://genesis-embodied-ai.github.io/genesis-nyx/latest/user_guide/advanced/splats.html).

## Nastavení FOV

Pro `NyxGaussianSplatCameraCfg` lze v `cameras.*.params` zadat úhly ve stupních:

```yaml
cameras:
  camera1:
    type: NyxGaussianSplatCameraCfg
    params:
      name: camera0
      width: 128
      height: 128
      fov_horizontal: 65.0
      fov_vertical: 65.0
      gaussian_splat_path: ./config_run/splat/splat_2.ply
      # Ostatní montážní/renderovací parametry zůstávají jako dosud.
```

- `fov_vertical`: svislé FOV výsledného obrazu.
- `fov_horizontal`: vodorovné FOV výsledného obrazu.
- Při zadání pouze jedné osy se druhá dopočítá z `width/height` pro čtvercové
  pixely. Při zadání obou se obě respektují i tehdy, když neodpovídají tomuto
  poměru stran.
- Staré `fov` zůstává aliasem **svislého** FOV; původně nešlo o dvě stejné
  hodnoty, druhá osa se odvozovala z poměru stran. Pokud zadáš zároveň `fov`
  a `fov_vertical`, musí souhlasit. Při přechodu je vhodné staré `fov` odstranit.
- Bez explicitních FOV zůstává projekce odvozená z původního focal length /
  aperture. Obyčejné `PinholeCameraCfg` a jiné backendy tato nová pole nepoužívají.

## Výřez z Full HD

Pro ideální kameru se stejnou pózou, vystředěným optickým středem a čtvercovými
pixely:

```text
1920×1080, VFOV 65° a odvozené HFOV přibližně 97,114°
    → středový crop 1080×1080
    → resize 128×128
```

má stejnou projekci jako přímý render 128×128 s oběma FOV 65°.
Rozdíly vyhlazení a šumu mezi Full HD a přímým malým renderem tím nezmizí.

**Do čtvercového výřezu nezadávej původní vodorovné FOV celého širokého obrazu.**
Například HFOV 97,114° + VFOV 65° při 128×128 zobrazí široký pohled stlačený
do čtverce, tedy jinou geometrii než středový crop. Nezávislé FOV dovolují i
takovou projekci; automaticky neprovádějí deployment crop ani korekci čočky.

Pokud výrobce uvádí horizontální FOV 65° pro celý 1920×1080 obraz, odpovídá
mu při těchto předpokladech vertikální FOV přibližně 39,430°. Středový čtvercový
výřez pak má přibližně 39,430° v obou osách, nikoli 65°.

## Náhled augmentace

`chairman_separate/calibrate_nyx.yaml` má zapnuté
`nyx_preview_augmentation: true`. Okno začíná čistým obrazem. **G** vylosuje
nové parametry jasu, kontrastu, gamma, RGB gains, šumu a rozmazání a zapne jejich
náhled; **V** přepíná mezi čistým a posledním vylosovaným vzhledem. Parametry se
vypíšou do terminálu. Změny vzhledu drží do dalšího G, snímací šum se mění každý
snímek. Ovládání platí pro volnou i robotovu kameru v aktivním ovládacím okně.

Náhled používá stejné funkce a rozsahy z `config_run/visual_augmentation.py`
jako DAgger. G vybírá z augmentovaných případů; při tréninku zůstává podle
`CLEAN_PROBABILITY` polovina epizod/sekvencí čistá. Základní render ani splat se
neupravuje. Augmentovaný náhled se počítá v rozlišení sítě podle
`nyx_preview_augmentation_size: [640,360]` a zvětší do okna, aby šum a blur měly
odpovídající velikost pixelů. Čistý náhled používá původní rozlišení kamery.
Při změně vstupního rozlišení studenta uprav i tuto dvojici.

## Jak se obě osy skutečně vykreslují

Nyx nativně přijímá svislé FOV a rozlišení, nikoli dvě nezávislé ohniskové
vzdálenosti. `metasim/utils/camera_projection.py` z požadovaných úhlů spočítá
poměr stran frusta `tan(HFOV/2) / tan(VFOV/2)` a interní renderovací rozlišení.
Renderer dostane tuto velikost a požadované svislé FOV. Interní obraz pokryje
požadovaný výřez a má alespoň tolik vzorků v každé ose jako výsledný obraz.

`GenesisHandler.get_camera_states()` následně přes
`NyxGaussianSplatRuntime.project_camera_rgb()` převede RGB na požadované
`height×width`. Převod je na stejném zařízení, používá bilineární vzorkování
středů pixelů a opravuje i zlomkový výřez vzniklý celočíselným zaokrouhlením
interního rozlišení. Mřížka se kešuje; uint8 RGB i pořadí envs zůstávají
zachované. Pokud jsou úhly a poměr stran kompatibilní, převod se přeskočí.

Například výstup 128×128 s HFOV 90° a VFOV 60° potřebuje interně 222×128,
nikoli Full HD. V tomto příkladu má výstup kamery 128×128.
Extrémní kombinace vyžadující interní rozměr nad 16384 se odmítnou před
alokací rendereru. Podpora se týká RGB; Nyx zde stejně jako dosud nevrací depth.

`camera.horizontal_fov`, `camera.vertical_fov` a `camera.intrinsics` popisují
výsledný obraz. Změna FOV se musí stejně promítnout do train/eval konfigurací;
současná studentská metadata nekontrolují úhly FOV, pouze rozměry a periodu.

## Ověření

Konfigurace DAgger v `chairman_separate` používají RGB výstup **640×360**
s HFOV 89,724604° a VFOV 58,546564°. Úhly vycházejí z naměřených ohniskových
vzdáleností D455 (`fx ≈ 321,541809 px`, `fy ≈ 321,106995 px`). Nyx adaptér
používá optický střed uprostřed obrazu a projekci bez zkreslení.
Po interním převzorkování v Nyx adaptéru předá `config_run/student_vision.py`
celý výstup kamery studentovi v rozlišení 640×360.
Kalibrační náhled má vlastní nastavení FOV pro porovnání s reálným obrazem.

Velikost studenta řídí `dagger_image_width` a `dagger_image_height` mimo sekci
kamery. Umožňuje to ponechat raw render oddělený od vstupu sítě. Adaptér ořezává
na cílový poměr stran a případný resize používá plošné filtrování. Například
reálný snímek 1280×720 se pro 640×360 zmenší 2× bez ořezu.
128×128 checkpointy při rekurentní evaluaci použijí původní rozměr z metadat;
nový trénink se standardním configem uloží [3,360,640]. Viz také
[README studenta](dagger_recurrent/README.md#architektura-a-rozhraní).

```bash
python -m unittest metasim.test.test_student_vision config_run.dagger_recurrent.test_student config_run.dagger_recurrent.test_pipeline
python -m unittest metasim.test.test_camera_fov
RUN_GENESIS_CAMERA_TESTS=1 python -m unittest metasim.test.test_genesis_camera_fov
```

CPU testy ověřují převody obou os, intrinsics, starý `fov`, shodu přímé čtvercové
projekce s intrinsics Full-HD cropu a výsledné paprsky proti analytické projekci.
Volitelný GPU test používá čtyři skutečné Nyx kamery a ověřuje i render
640×360 → přímý vstup 640×360 → skutečný ResNet forward/backward na GPU.
Kontroluje parametry rendereru, velikost/dtype obrazů a deferred cache.
Potřebuje lokální G1/scénu/splat a funkční Genesis/Nyx.
