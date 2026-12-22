# Photos

Export your library to a directory:

```sh
ente photos export "$HOME/Pictures/Ente"
```

Progress goes to the terminal while originals download:

```
Refreshing album metadata.
Refreshing selected albums and Favorites.
Maintaining 1200 selected copies.
Completed 480/1200 selected copies.
/home/alice/Pictures/Ente: 1200/1200 album copies complete, 1200 exported, 0 moved to Trash, 0 failures (0 conflicts).
```

An album copy is a photo placed in an album; a photo in two albums is two copies, and the summary counts copies. The command exits with status 0 when every copy is complete and 1 otherwise. Press Ctrl-C to stop; the next run continues where it left off.

## Choose albums

```sh
ente photos export "$HOME/Pictures/Ente" --album Holidays --album Family
ente photos export "$HOME/Pictures/Ente" --exclude-album Screenshots --exclude-shared --exclude-hidden
```

An album selector is an album ID or its exact, case-sensitive name; find both with `ente photos album list`. `--exclude-shared` leaves out albums owned by other accounts, and `--exclude-hidden` leaves out hidden albums; files hidden individually inside an exported album are still exported. Filters apply to the run you pass them to; files already exported from an album you now exclude stay where they are.

## Export layout

```
Ente/
├── export.json
├── Holidays/
│   ├── metadata.json
│   ├── IMG_0001.jpg
│   ├── IMG_0002.heic
│   ├── IMG_0002.mov
│   └── metadata/
│       ├── IMG_0001.jpg.json
│       ├── IMG_0002.heic.json
│       └── IMG_0002.mov.json
└── Trash/
    └── 2019 trip/
```

- `export.json` records which account the export belongs to in `userID`.
- `<Album>/metadata.json` is the album record: `title` and an `ente` object with `albumID`, `ownerID` and `type`. When `ownerID` equals the `userID` in `export.json`, you own the album.
- `<Album>/<file>` is the original. A Live Photo is exported as separate image and video files with the same name and different extensions.
- `<Album>/metadata/<file>.json` holds the metadata for one file: `title`, `photoTakenTime`, `geoData`, `description`, `favorited`, and an `ente` object with `fileID` and `type`.
- `Trash/` holds albums and files that were removed from your library or from an album since the last run.

Characters that are not portable across filesystems are replaced with `_` in names; a name that is already taken gets a numeric suffix such as `-1`.

## Keep an export updated

Run the same command again. Unchanged files are reused, new files are exported, renamed albums are renamed on disk, and removed items move to `Trash/`. The CLI leaves matching album and photo metadata files in place. When the CLI detects edits to a generated metadata file, it restores the library version.

Edits you make to an exported original are protected: the CLI leaves the file alone, reports `conflict: at /home/alice/Pictures/Ente/Holidays/IMG_0001.jpg: locally changed media`, and counts it under `failures (conflicts)`. A file of your own that occupies a path the export needs is reported the same way and left alone. To take the library version again, move the edited file elsewhere and rerun; a missing original is downloaded again.

## Save space with hard links

```sh
ente photos export "$HOME/Pictures/Ente" --hardlinks
```

A photo that is in several albums is stored once and linked from each exported album folder; the copy it links to can also be in `Trash/` or in an album you no longer export. Linked files share contents, timestamps and permissions: editing one changes every copy. Later runs without the flag keep the links. The destination filesystem must support hard links.

## Reconnect or adopt an export

To adopt (`--adopt`) an export means to take over one made by the previous CLI or the Ente Photos desktop app, or to reconnect an export this CLI made after you moved it or lost the CLI home. Without the flag, the CLI refuses:

```
Error: cannot open Photos export /home/alice/Pictures/Ente: This folder contains an export from the old CLI or Ente Desktop. Use --adopt if you want to take it over.
```

1. Stop the previous CLI job or the desktop app's export.
2. Log in with the account that made the export.
3. Run `ente photos export "$HOME/Pictures/Ente" --adopt`, with the same album filters as before or none. The CLI checks the existing files before taking over.

The flag cannot adopt an arbitrary folder of photos; the folder must contain an export it recognises. Learn more in [Migration](./migration.md#take-over-a-photos-export).

## Upload a folder

```sh
ente photos upload "$HOME/Pictures"
ente photos upload "$HOME/Pictures/Rome" "$HOME/Pictures/Paris" --dry-run
ente photos upload "$HOME/Downloads/IMG_0001.jpg" --album Holidays
ente photos upload "$HOME/immich-archive" --dry-run
ente photos upload "$HOME/Pictures" --yes --no-input --json
ente photos upload "$HOME/Pictures" --log "$HOME/upload.log"
```

`upload` encrypts photos and videos on your device and uploads them to your account, as drag and drop in Ente Desktop does. It shows the albums and files first, then asks for confirmation:

```
Looking for photos and videos.
Checking what is already on Ente.
TO UPLOAD  UNCHANGED  ALBUM ID          ALBUM
412        0          new               Paris
64         31         1580559962387112  Rome
Skipping /home/alice/Pictures/Rome/map.pdf: unsupported.
Upload 476 files to 2 albums? yes
[=============>                ] 212/476 files · 1.2 GB / 3.4 GB · 8.1 MB/s · ETA 4m 31s
476 uploaded, 0 added from other albums, 0 already uploaded, 31 unchanged, 1 skipped, 0 failed.
```

While files upload, a bar shows how many are on Ente, how many bytes are uploaded, the speed and the time left. Bytes are the sizes of the files on your device, and a large file moves the bar as each 20 MB part is uploaded. Files that are already on Ente, skipped or failed count as done when the CLI gets to them. When stderr isn't a terminal, for example when it goes to a file, the CLI prints a line every 10 seconds instead:

```
Uploaded 212/476 files, 1.2 GB of 3.4 GB, about 4 min left.
```

`--log FILE` adds a record of the run to the end of `FILE`, one line each with the local date and time: the paths and options, the plan with every skipped file, a line for each file uploaded, added from another album, already uploaded, skipped or failed, with its Ente file ID, notes about files the CLI could not fully read, such as unreadable metadata or a Live Photo it did not pair, and the result or the error that stopped the run. Files skipped because an earlier run uploaded them are counted, not listed. The log starts before the CLI logs in, so it also records a run that stops there. The log file can't be a photo, video or JSON file, or a file you are uploading, and `--log` can't be combined with `--dry-run`.

```
2026-12-20 14:03:11 Starting ente photos upload, CLI 0.4.10.
2026-12-20 14:03:11 Paths: /home/alice/Pictures
2026-12-20 14:03:11 Albums: one per folder; up to 4 files at once.
2026-12-20 14:03:15 Uploaded /home/alice/Pictures/Rome/IMG_0001.jpg to "Rome" as file 1580559962387113.
2026-12-20 14:03:16 Failed /home/alice/Pictures/Rome/IMG_0002.jpg: larger than your available storage
2026-12-20 14:09:40 Finished.
```

`--dry-run` shows the plan without uploading or creating anything. `--yes` approves the upload; `--no-input` disables prompts and requires `--yes` unless previewing. Up to 4 files are uploaded at once; change that with `-j N` or `--jobs N`.

Each folder that directly holds photos or videos becomes an album with the folder's name, and a file you pass directly goes into an album named after the folder it is in. Files in a folder named `metadata`, which Ente exports use, belong to the folder above it. Folders with the same name share an album. If you own an album with exactly that name, the files go there, unless the album is hidden; otherwise the CLI creates one. `--album NAME` puts everything into one album instead.

- An image and a video that form a Live Photo are uploaded as one file, and count as one.
- Google Takeout JSON files provide dates, locations, captions and album names, and favorites go into your Favorites.
- Folders written by [immich-go](https://github.com/simulot/immich-go)'s `archive` command are read as described below.
- Hidden files and folders (names starting with a dot) and symbolic links inside folders are skipped and counted. Unsupported files, empty files and files of 10 GB or more are skipped and listed. `.txt`, `.html` and `.xmp` files are ignored.

### immich-go archives

To move an Immich library, or a Google Takeout that immich-go has sorted, write it to a folder with `immich-go archive from-immich --write-to-folder ~/immich-archive …` (or `from-google-photos`), then upload that folder:

```sh
ente photos upload "$HOME/immich-archive" --dry-run
```

The CLI reads the `.JSON` file immich-go writes next to each photo and video:

- The file gets its original name, so `IMG_1~1.jpg`, which immich-go renamed to avoid a clash, is uploaded as `IMG_1.jpg`.
- Its date, location and caption come from the JSON, ahead of those in the file.
- A file goes into each album the JSON lists, and is uploaded once. A Live Photo's video goes wherever its photo goes. Files without an album list go into one album named after the folder you gave, here `immich-archive`, instead of one album per month folder. `--album NAME` still puts everything into one album.
- Favorites go into your Favorites, which the CLI creates if you have none. Archived files are uploaded archived. Files already on Ente keep their state.
- Files trashed in Immich are skipped and listed as `trashed in Immich`.

Archives that immich-go makes from Immich don't record which albums a file is in, so their files go into the album named after the folder, or the one you give with `--album`. Archives it makes from Google Takeout do. A file in several albums counts once for each album in the plan and the totals.

Press Ctrl-C to stop once the files being uploaded are done, or twice to stop right away. The next run continues where it left off: files uploaded from this device that have not changed since and are still in the album are skipped without being read. A file that is already in the album, with the same name, type and contents, is not uploaded again, whichever device or app it came from. If only another of your albums has it, the CLI adds that file to the album instead of uploading a copy. It does not look in hidden albums. Only one upload runs at a time for each account in a CLI home.

Install [ffmpeg](https://ffmpeg.org/) to give videos thumbnails, durations, dates and locations; the CLI uses `ffmpeg` and `ffprobe` when they are on your `PATH`. Without them it shows a warning and continues: videos get a placeholder thumbnail, and most Live Photos are uploaded as separate photos and videos.

The command exits with status 0 when every file is on Ente or was skipped as above, and 1 otherwise. If your login or subscription has expired or your storage is full, it stops, and you can run it again once that is resolved. The plan and progress go to stderr.

With `--json`, `upload` returns one object:

- `dryRun`, and `complete`, which is `true` when nothing failed and nothing is left to upload.
- `stopped`: `null`, or why the run stopped early: `interrupted`, `sessionExpired`, `subscriptionExpired` or `storageLimitExceeded`.
- `albums`: `id` (`null` until the album is created), `name`, `new`, `files` and `completed`.
- `files`: the counts `total`, `uploaded`, `addedToAlbum`, `alreadyUploaded`, `unchanged`, `placeholderThumbnails`, `favorited`, `archived`, `failed` and `remaining`. `unchanged` counts files skipped because an earlier run uploaded them, `remaining` files not uploaded yet, `favorited` files added to Favorites and `archived` files uploaded archived.
- `skipped`: `path` and `reason` (`unsupported`, `empty`, `tooLarge` or `trashed`).
- `failures`: `path` and `reason`.
- `hidden` and `links`: how many hidden files and folders and symbolic links inside folders were skipped.

## Find and download a file

```sh
ente photos album list
ente photos file list --album Holidays
ente photos file view IMG_0001.jpg
ente photos file download 1580559962386999 --output ./IMG_0001.jpg
```

Use `file view` to check a photo's date, location, file size and resolution in megapixels without downloading the original.

A file selector is a file ID or an exact name; when several files share a name, the CLI lists the candidates and you pick an ID. Download prints `Downloaded "IMG_0001.jpg" to ./IMG_0001.jpg.` and refuses to overwrite an existing file. A Live Photo downloads as a ZIP archive. Lists show 100 results and then print `Showing first 100 results; use --limit N or --all to see more.` on the terminal.

## Filter and sort files

```sh
ente photos file list --type video --since 2024-01-01 --before 2025-01-01
ente photos file list --year 2024 --month 3 --search beach
ente photos file list --month 2 --day 29
ente photos file list --search "beach sunset" --no-location
ente photos file list --sort size --limit 20
ente photos file list --type video --min-size 500MB
```

- `--type` takes `image`, `video` or `livephoto`; repeat it to include several types.
- `--since` and `--before` take a date such as `2024-06-01`, a date and time such as `2024-06-01T10:00`, or an RFC 3339 timestamp with a timezone, which is read in your computer's time zone. They compare it with the file's date, shown in the `DATE` column: `dateTime` when recorded, otherwise `createdAt` in your computer's time zone. `--since` includes the given day or time and `--before` excludes it.
- Use any combination of `--year`, `--month` (1 to 12) and `--day` (1 to 31) to filter by the file's date. For example, `--day 15` matches the 15th of every month.
- `--search` finds files where every word occurs in either the name or the caption, ignoring case.
- `--no-location` keeps files without a location.
- `--min-size` and `--max-size` keep files whose `sizeBytes` is at least or at most the given size. Both accept KB, MB, GB or TB in powers of 1024, such as `500KB`, `100MB` or `1.5GB`. `sizeBytes` is the size of the stored encrypted file, slightly larger than the original. Files with an unknown size are left out.

A file must match every filter you pass. `--sort date` lists the newest files first and `--sort size` the largest first; add `--reverse` for the opposite order. Files with an unknown size sort as the smallest, and ties keep ID order. Without `--sort`, files are listed by ID.

## Find and remove duplicates

```sh
ente photos duplicates list
ente photos duplicates remove
```

`list` shows exact duplicate groups, their files and albums, which copy will be kept, and reclaimable space, largest first. Lists show 100 groups; use `--all` or `--limit N` to see more. `remove` lets you select groups with space and continue with enter, then shows the plan and asks for confirmation.

Select group IDs from the list, preview cleanup, or select all groups:

```sh
ente photos duplicates remove 1580559962386999 --dry-run
ente photos duplicates remove 1580559962386999 --yes --no-input
ente photos duplicates remove --all --dry-run --json
```

Group IDs are the smallest file ID in each group. Removal refreshes metadata first; a group ID that no longer exists stops the command. `--all` selects every current group, including those beyond the 100 that `list` shows by default. `--dry-run` previews without changes. `--yes` approves removal; `--no-input` disables prompts and requires IDs or `--all`, plus `--yes` unless previewing.

Duplicates are matched by stored hashes among files you own in non-hidden albums you own. Files with any hidden album membership are excluded, even if they also belong to a visible album. The CLI keeps a copy with a caption first, then one with an edited name or date. It preserves album memberships before moving extra copies to Ente's trash. Files are not permanently deleted. If interrupted, list duplicates again before retrying.

With `--json`, `list` returns an array and `remove` returns one object; see [Read as JSON](#read-as-json) for fields. Previews and progress go to stderr.

## Review uploads waiting for approval

```sh
ente photos album pending list Holidays
ente photos album pending approve Holidays
ente photos album pending reject Holidays
```

When a public link has Require approval on, files that guests add stay out of the album until the owner or an admin reviews them. `list` shows the uploads waiting in an album, newest first. Lists show 100 files; use `--all` or `--limit N` to see more. `approve` and `reject` let you select uploads with space and continue with enter, then ask for confirmation.

Select file IDs from the list, preview the change, or select every upload:

```sh
ente photos album pending approve Holidays 1580559962386999 --dry-run
ente photos album pending approve Holidays 1580559962386999 --yes --no-input
ente photos album pending reject Holidays --all --yes --json
```

The album is an ID or exact name. Each command reads the current uploads from the server first; a file ID that is no longer waiting stops the command. `--all` selects every waiting upload, including those beyond the 100 that `list` shows by default. `--dry-run` previews without changes. `--yes` approves the change; `--no-input` disables prompts and requires IDs or `--all`, plus `--yes` unless previewing.

Approved files join the album for everyone who can see it. Rejected files stay out of the album and move to the album owner's trash. An upload that cannot be decrypted is reported on stderr with its ID and makes `list` exit with an error after printing the rest; approve or reject it by ID. In an album you cannot review, the list is empty. See [Troubleshooting](./troubleshooting.md#pending-uploads-cannot-be-reviewed).

With `--json`, `list` returns an array and `approve` and `reject` return one object; see [Read as JSON](#read-as-json) for fields.

## Find files by place

```sh
ente photos place list
ente photos place list --countries --album Holidays
ente photos file list --place lisbon
ente photos file list --country JP --type video
ente photos file list --near 48.8566,2.3522 --radius 10
```

`place list` shows the cities where your files were taken, with the number of files in each, most first. `--countries` lists countries instead. Places come from each file's location; files without one are not counted. Locations that match no city or country in the dataset are omitted from that list, so city and country totals can differ. Country filters use the groups shown by `place list --countries`, which can differ from a city's country. For example, photos in French Guiana count under France.

`--place` keeps files taken in a city whose name contains the given text. When one of the cities `place list` shows for the same `--album` has exactly that name, only cities with that name match, so `--place nice` leaves out Venice. `--country` takes a two-letter code such as `PT`, or a full English country name, which matches only that country, so `--country niger` leaves out Nigeria; other text matches every country whose name contains it. `UK` also works for the United Kingdom, whose code is `GB`, and an unknown two-letter code is an error. Both ignore case and accent marks, and combine with the other filters. Type letters such as ł or ø as `place list` shows them: `--place wrocław` finds Wrocław, but `--place wroclaw` does not.

`--near LAT,LON` with `--radius KM` keeps files taken within that distance of a point, given in decimal degrees. It uses the same check as location tags in the Ente apps, needs no location data, and leaves out files without a location. Both flags are required together.

The first time you use places, the CLI downloads about 7 MB of location data from Ente (`assets.ente.com`) and keeps it in the CLI home, where all your accounts share it. After that, places work with `--offline`. The location data is adapted from [GeoNames](https://www.geonames.org/) and the European Commission Joint Research Centre's [GHS-UCDB R2024A](https://doi.org/10.2905/1a338be6-7eaf-480c-9664-3a8ade88cbcd), both under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and from [Natural Earth](https://www.naturalearthdata.com/), which is in the public domain.

## Find files by person

```sh
ente photos people list
ente photos people list --album Holidays
ente photos file list --person "Ada Lovelace"
```

`people list` shows the people saved in Ente Photos with the number of files each one is in, most first. A person's files are the photos and videos assigned to them in the Ente apps, including files in hidden albums. People with none of their files in the selected albums are left out. Hidden and ignored people are listed too, with `HIDDEN` set to `yes`.

`--person` keeps the files of the person with that ID or exact, case-sensitive name; when several people share a name, the CLI lists the candidates and you pick an ID. It combines with the other filters.

People need machine learning to be on for your account; turn it on in the Ente Photos app under `Settings > Machine learning` or with `ente photos ml enable`. Name people in the Ente apps; the CLI can [add new faces to them](#group-faces-and-name-people) but does not name them. It checks the setting whenever it refreshes people, and if machine learning is off, it removes the people and machine learning data it synced and stops with an error.

## Find files with Discover

```sh
ente photos discover list
ente photos discover list --album Holidays
ente photos file list --discover screenshots
ente photos file list --discover "qr codes" --since 2025-01-01
```

`discover list` shows the categories from the Discover section of the Ente Photos app that have files, with the number of files in each, most first. The categories are Identity, Screenshots, QR Codes, Receipts, Notes, Memes, Visiting Cards, Babies, Pets, Selfies, Wallpapers, Food, Celebrations, Sunset, Hills and Greenery. As in the app, Identity, Screenshots, QR Codes, Visiting Cards and Wallpapers leave out videos.

`--discover` keeps the files in a category, given by name and ignoring case. It combines with the other filters and keeps the usual order and `--sort`.

Discover uses the machine learning results saved for your files, so a file appears once an Ente app on one of your devices, or [`ml index`](#index-your-library), has indexed it. It covers files you own, including files in hidden albums; files others share with you are not included. Like people, Discover needs machine learning to be on for your account, and if it is off, the CLI removes the people and machine learning data it synced and stops with an error.

Each online run downloads the results for the files the CLI has synced. Without `--album`, the first run covers your whole library and can take a while; with `--album`, results for other albums follow once their files are synced, by the CLI or by a later `file list`. After that, runs download only what changed and what is still missing. If a download fails or a file's results cannot be read, the command still lists what it has and tries that file again next time; when the file is among the selected ones, it also reports that the results are incomplete. Files that have not been indexed yet appear in a later run, once their results exist. The CLI keeps the results encrypted in your account's folder in the CLI home. If they cannot be opened or turn out to be damaged, the next online run deletes them and downloads them again. If the CLI cannot build its search index from them, for example because the disk is full, Discover warns and searches the downloaded results directly.

## Find similar photos

```sh
ente photos similar list
ente photos similar list --album Holidays
ente photos similar list --threshold 0.02 --sort date
```

`similar list` groups photos that look alike, as Similar images in the Ente Photos app does. Near-identical copies are grouped first, whoever is in them. Then each remaining photo, newest first, is grouped with the photos within `--threshold` of it that show the same people. The threshold runs from 0.01 to 0.15 and defaults to 0.04; lower values mean a closer match. Each photo is compared with its 100 closest matches among the photos covered. A group's distance is the largest distance from the photo it was formed around, and its tier comes from that distance: `close` up to 0.001, `similar` up to 0.02 and `related` above that.

Groups are sorted by total size; use `--sort date` to put the group with the newest photo first or `--sort count` for the groups with the most photos. Within a group, favorites come first, then the largest files, and the `DATE` column shows each photo's date as `file list` does. With `--album`, the CLI also refreshes your Favorites and hidden albums; with `--offline`, it uses what the last online run synced. `--exact` compares every pair of photos instead of using the faster approximate search, like the exact search option in the app. Lists show 100 groups; use `--all` or `--limit N` to see more. The CLI only lists the groups and does not move anything to trash.

Similar photos cover photos you own, not videos. As in the app, a photo in any hidden album is left out, even if it is also in a visible album, so `--album` with a hidden album lists nothing. If the details of one of your albums cannot be read, `similar list` stops, because it cannot tell whether that album is hidden. With `--offline` and `--album`, an earlier online run must have synced your hidden albums. Like Discover, the CLI uses the machine learning results the Ente apps saved and downloads them the same way, reads the people saved in Ente Photos, and needs machine learning to be on for your account.

## Summarize a year with Rewind

```sh
ente photos rewind
ente photos rewind --year 2025 --json
```

```
Year          2025
Files         5210 (top 10% of Ente users)
Color         berryBlue (31% of classified photos)
Places        Lisbon, Porto, Amsterdam (2140 km)
Busiest day   2025-06-14 (182 files)
Favorites     96 files
Weekly habit  Saturday (24% of photos and videos), mostly at 11:00
Badge         sunChaser (64)
Scrapbook     12 picks
Finale        12 picks
People race   Ada (412), Grace (380), Alan (122)
New faces     2 (Grace, Alan)
ML coverage   98%
```

`rewind` computes the statistics and photo picks behind Ente Rewind, the yearly recap in the Ente Photos app, so that you or an agent can build your own recap from them. It prints one line per chapter; `--json` returns every chapter with the IDs of its picked files, best first. Without `--year`, it covers the current year, or the previous year until January 17. The CLI does not write the story or render images; use `file download` to fetch the picked files.

A chapter appears only when the year has enough photos for it, as in the app:

- `totals`: how many files you took that year and, for large libraries, how that compares with other Ente users.
- `color`: the color that stands out most in your photos.
- `places` and `tour`: the cities you took photos in, the distance between them and the stops along the way. Like `place list`, these need the location data the CLI downloads on first use; if it cannot be loaded, Rewind leaves them out and reports the result as incomplete.
- `spots`: places you kept returning to.
- `busiestDay`, `favorites` and `weeklyHabit`: the day with the most photos, your favorites, and the weekday you take the most photos on with its busiest hour. `percent` is that weekday's share of the photos and videos you took that year, leaving out hidden files and files in junk albums such as screenshots or WhatsApp. `hourFileIds` holds up to three picks from that hour and `fileIds` the further picks from that weekday, which can include the same hour.
- `badge`: one badge, such as `earlyBird`, with a number when the badge has one.
- `scrapbook` and `finale`: the best photos across the year and the best of your favorites.
- `peopleRace` and `newFaces`: the three people in the most photos, with running totals by month, and the people you first photographed that year.

Rewind covers files you own, by the file's date as `file list` shows it: `dateTime` when recorded, otherwise `createdAt` in your computer's time zone; set `TZ` to use another zone. `totals` counts every file, but picks come only from photos and videos that are neither hidden nor archived. Once Rewind has synced your people, picks also leave out photos of people you hide from memories in Ente Photos.

`color`, the people chapters and some badges use the machine learning results the Ente apps saved, downloaded as for Discover. `mlCoveragePercent` is the percentage of the year's photos and videos that have both face and CLIP results; `color`, `peopleRace` and the badges use whatever results exist, so they can change as more files are indexed; `newFaces` also needs results for 90% of your photos and videos from earlier years. `mlCoveragePercent` is `null` when machine learning is off for your account or, offline, when this device has no machine learning data. If an earlier online run stopped during its first machine learning sync, an offline run stops too; run it online again. If machine learning is off, Rewind leaves those chapters out, removes the people and machine learning data the CLI synced, and reports the rest. If the people cannot be refreshed, Rewind uses the people synced earlier and reports the result as incomplete. If the details of an album cannot be read, Rewind stops, as `similar list` does, because the album could be hidden. People chapters cover the people you named in Ente Photos; you, the person linked to your account email, are left out of them. Groups of faces you have not named, and likes on shared photos, are not included.

With `--json`, `rewind` returns `year`, `mlCoveragePercent` and `chapters`. Each chapter is `null` when it does not appear:

| Chapter               | Fields                                                                            |
| --------------------- | --------------------------------------------------------------------------------- |
| `totals`              | `files`, `topPercent` (nullable), `fileIds`                                       |
| `color`               | `color` (such as `berryBlue`), `percent`, `fileIds`                               |
| `places`              | `distanceKm`, `cities` (`name`, `country`, `fileCount`, `fileIds`)                |
| `spots`               | `spotCount`, `fileCount`, `fileIds`                                               |
| `busiestDay`          | `date`, `fileCount`, `fileIds`                                                    |
| `favorites`           | `fileCount`, `fileIds`                                                            |
| `weeklyHabit`         | `weekday` (such as `monday`), `hour`, `percent`, `hourFileIds`, `fileIds`         |
| `badge`               | `id` (such as `earlyBird`), `value` (nullable)                                    |
| `scrapbook`, `finale` | `fileIds`                                                                         |
| `tour`                | `cityCount`, `countryCount`, `stops` (`city`, `countryCode`, `date`, `fileCount`) |
| `peopleRace`          | `people` (`personId`, `name`, `fileCount`, `monthlyCounts`, `faceIds`, `fileIds`) |
| `newFaces`            | `count`, `faces` (`personId`, `name`, `faceIds`, `fileIds`)                       |

Dates are `YYYY-MM-DD`. A `personId` is an `id` from `people list`, and a face ID starts with the ID of the file the face is in. `color.percent` is the share of the year's photos that have CLIP color scores, leaving out videos, hidden files and junk albums, whose main color is `color`.

## See today's memories

```sh
ente photos memories list
ente photos memories list --json
```

```
On this day (5 files)
ID        NAME          DATE
10234571  IMG_2041.jpg  2023-12-09T18:20:31
10234570  IMG_2040.jpg  2023-12-09T18:19:02
8812345   IMG_0912.jpg  2019-12-09T10:12:44
8812344   IMG_0911.jpg  2019-12-09T10:11:58
8812301   IMG_0890.jpg  2019-12-09T09:40:13
```

`memories list` shows the memories the Ente Photos app would pick for the top of its home screen today, including On this day, people, trips, themes such as beaches or sunsets, and earlier weeks, months and years. Each memory lists up to 20 files. Use `file download` to fetch them. Titles are in English, worded as in the app, such as `Ada is 30!` or `Trip to Lisbon`. The list shows up to 100 memories by default. Use `--all` or `--limit N` to change how many memories are listed.

The app remembers which memories it has shown you and moves on to others; the CLI keeps no such history, so its picks change once a day instead. It picks the memories the app would show at noon on the current day, so runs on the same day pick the same memories unless your library changes.

Memories cover your files and the files others share with you, by the file's date as `file list` shows it: `dateTime` when recorded, otherwise `createdAt` in your computer's time zone; set `TZ` to use another zone. As in the app, hidden and archived files, files in hidden or archived albums, and screenshots are left out. On this day also leaves out any file in one of your other junk albums, such as WhatsApp or Downloads, even when the file is also in another album. If the details of an album cannot be read, `memories list` stops, as `similar list` does, because the album could be hidden.

People and theme memories use the machine learning results the Ente apps saved for your own files, downloaded as for Discover, and the people saved in Ente Photos; people you hide from memories are left out. If machine learning is off for your account, `memories list` leaves them out and removes the people and machine learning data the CLI synced. If an earlier online run stopped during its first machine learning sync, an offline run stops too; run it online again. An offline run also stops when this device has machine learning data but has not synced people yet, for example after only `discover list`. Once both are synced, results that have not finished downloading do not stop it; if any are for files that memories can include, the list is reported as incomplete. If the people cannot be refreshed, it uses the people synced earlier and reports the list as incomplete. Trips use the location data the CLI downloads on first use, as for `place list`, to tell homes, countries and cities apart; if it cannot be loaded, trips are approximate and named by year, and the list is reported as incomplete. Memories of faces you have not named and the app's newer memory formats, such as Then & now, are not included.

With `--json`, `memories list` returns an array of memories, each with `title`, `type` (`onThisDay`, `people`, `trip`, `theme`, `time` or `yearsAgo`) and `files` (`id`, `name`, `createdAt`; nullable `dateTime`).

## Machine learning

```sh
ente photos ml enable
ente photos ml index
ente photos ml status
ente photos ml search "beach at sunset"
```

The CLI can do the machine learning work of Ente Desktop: find the faces in your photos, prepare them for search by description, and add new faces to the people you named. Everything runs on your computer. The results are saved to your account, end-to-end encrypted, and the Ente apps use them instead of indexing those files again. `photos upload` does not index; run `ml index` afterwards.

`ml enable` turns on machine learning for your account, the same setting as `Settings > Machine learning` in the Ente Photos app. The other commands here refuse to run while it is off. `ml disable` turns it off and removes the people and machine learning data stored on this device; results already saved to your account stay there.

**Released builds for macOS and Linux:** `ml index` and `ml search` need a [build from source](./install.md#build-from-source). The released macOS build is signed in a way that lets it load only libraries from Ente or Apple, and the released Linux builds are static, so neither can load ONNX Runtime. They stop at once with `this build of ente can't load the machine learning runtime`. On Linux, build on a glibc-based system such as Debian, Ubuntu or Fedora. The released Windows builds can run both commands, and the other commands work in every build.

### Index your library

```sh
ente photos ml index
ente photos ml index --album Holidays --log "$HOME/ml-index.log"
ente photos ml index --retry-failed --cpu
```

```
Indexing 5210 files.
Preparing the machine learning models.
file 1580559962386412 (scan.psd) failed: cannot be converted to JPEG
[=========>                    ] Indexing · 1840 / 5210 files · 62/min · ETA 54m 21s
Indexed 5207 files with CoreML, finding 6120 faces.
Already indexed: 812 files.
Failed: 3 files (1 cannot be converted to JPEG, 2 cannot be decoded).
Added new faces to 4 named people.
```

`ml index` covers the photos, videos and Live Photos you own, including hidden and archived ones, newest first. Files others share with you are not indexed; their owner's devices do that. As in Ente Desktop, a video is indexed from its thumbnail and a Live Photo from its photo, and other files over 100 MB are not indexed. `--album` limits the run to one album.

The first run downloads the models and the ONNX Runtime library, about 200 MB, into the CLI home, where all your accounts share them. For each photo, the CLI then downloads the original, up to 4 at a time, and does not keep it. The models run on the GPU when they can, with CoreML on macOS and WebGPU on Linux and Windows; `--cpu` uses only the CPU. On Linux with an NVIDIA GPU, `--cuda` runs them with CUDA; see [Run on an NVIDIA GPU](#run-on-an-nvidia-gpu).

A large library can take many hours, so you can leave it running overnight. On a Mac, keep the computer awake with:

```sh
caffeinate -i ente photos ml index
```

Press Ctrl-C to stop once the files in progress are done, or twice to stop right away. The next run continues where it left off. While `ml index` runs, other commands for the same account in that CLI home wait for it, and a second `ml index` is refused.

When stderr isn't a terminal, the CLI prints a line every 10 seconds instead of the bar. `--log FILE` adds what became of each file, with full error details, and the result to the end of `FILE`.

### Failed files and network errors

A file that cannot be indexed because of the file itself, such as a damaged photo, is recorded on this device and skipped by later runs. `ml status` lists these files with the reason, and `ml index --retry-failed` tries them again.

Camera RAW, HEIC, TIFF and PSD files that the CLI cannot read itself are converted first: with `sips`, which is part of macOS, or with [vips](https://www.libvips.org/) on Linux and Windows when it is on your `PATH`. If `vips` is missing, the summary says so; install it, then run with `--retry-failed`.

Network errors never mark a file as failed. The CLI retries, then leaves the file for a later run. After 10 files in a row fail this way, it stops with `server unreachable, run again later`.

`ml index` exits with status 1 when it stops early, cannot update a named person or cannot read some of your files' details, and 0 otherwise, even if some files failed or were left for a later run. In a script, check `complete`, `failed` and `retryLater` in the `--json` summary, which has these fields:

- `complete`: `true` when the run finished and left no file for a later run. Failed files do not change it.
- `stopped`: `null`, or why the run stopped early: `interrupted`, `serverUnreachable`, `sessionExpired`, `storageFull` or `failed`.
- `files`: how many files are covered. `selected` counts those that needed indexing at the start.
- `indexed`, `alreadyIndexed`, `failed`, `skippedFailed` (failed in an earlier run), `retryLater`, and `conflicts` (another device saved results at the same time): how many files ended each way.
- `failedByReason`: an object with a count per reason, such as `decode` or `too_large`.
- `faces`, `petsIndexed`, `clusteredFaces`, `peopleUpdated`, and `peopleConflicts` (people changed elsewhere meanwhile; run again to update them).
- `filesUpgraded` and `facesAdded`: with [`--override`](#add-faces-to-photos-other-devices-indexed), how many files other devices indexed got faces added, and how many faces they got. `notUpgraded`: how many of those files were left as they were because their face results are for an image of another size.
- `captioned`, `noText` and `captionFull`: with [`--ocr`](#add-the-text-in-photos-to-their-captions), how many photos got their text in their caption, had no text, or had a caption without room for their text.
- `accelerator`: `coreml`, `webgpu`, `cuda` or `cpu`, or `null` when nothing was indexed.

### See what is indexed

```sh
ente photos ml status
ente photos ml status --album Holidays --json
```

```
Files         6022
Indexed       6019
Waiting       0
Failed        3 (2 cannot be decoded, 1 cannot be converted to JPEG)
Pets indexed  0
Faces         7304
Clusters      58
Named people  12

FILE ID           FAILED AT                    REASON
1580559962386412  2026-12-22T01:14:09.120533Z  cannot be converted to JPEG
1580559962386730  2026-12-22T01:31:44.902117Z  cannot be decoded
1580559962387051  2026-12-22T02:02:18.447806Z  cannot be decoded
```

`Indexed` counts files with both face and search results, whichever device made them. `Failed`, `Pets indexed` and `Clusters` describe this device only. With `--album`, `Clusters` and `Named people` still cover the whole account.

### Group faces and name people

```sh
ente photos ml cluster
ente photos people clusters
ente photos people clusters --limit 10 --crop "$HOME/faces"
```

`ml index` ends by grouping similar faces. New faces that match someone you named in Ente Photos are added to that person on your account, so your other devices show them too. `ml cluster` does the same without indexing, for example after other devices indexed your photos. Both cover all your files.

Groups without a name stay on this device. `people clusters` lists those with at least two faces, with the most faces first:

```
CLUSTER                         FACES  FILES  NEWEST FILE
cluster_V1StGXR8Z5jdHi6BmyT4ab  41     38     1580559962386999
cluster_3f9KqLw7xYp2NcRd8sUvEh  12     12     1580559962385120
```

`--crop DIR` also writes the best face of each listed group to `DIR/<cluster ID>.jpg`, so that you can tell who it is; it needs the network and replaces existing crops. Name, merge or hide people in the Ente Photos app. `photos memories` and `photos rewind` reset the groups on this device to your named people; run `ml cluster` to group the other faces again.

### Search by description

```sh
ente photos ml search "beach at sunset"
ente photos ml search dog --album Holidays --limit 10
```

```
ID                NAME          DATE                 SCORE
1580559962386999  IMG_0001.jpg  2024-06-01T20:41:07  0.284
1580559962386998  IMG_0007.jpg  2023-08-14T19:58:30  0.251
```

`ml search` finds indexed files that show what you describe, best match first, like magic search in the Ente apps. The text is compared on your computer and is not sent anywhere. Files with a score below 0.175 are left out. Hidden and archived files are included, and files others share with you are not. The first search downloads the text model, about 70 MB, and ONNX Runtime if it is not there yet; after that, search works with `--offline`. To search names and captions instead, use `file list --search`.

### Find more faces

`ml index` finds more faces than the Ente apps, in the files it indexes itself. Like the apps, it looks for faces in the whole photo; for a photo larger than 1280 pixels, it then also looks in overlapping 1280-pixel tiles of it, which finds faces too small for the first pass, such as people in the background of a group photo. A face found only in a tile is kept when it is at least 32 pixels across. This takes longer than the apps' single pass. The results use the same models and format as the apps, which show the faces in People once they sync.

To try another face detector, pass an ONNX model with `--face-detector`:

```sh
ente photos ml index --face-detector ~/models/face-detector.onnx
```

It has to take and return what the bundled YOLOv5-face detector does: one float input of shape `[1, 3, 640, 640]`, and an output of rows of 16 values (box, score, five landmarks and class). The run stops before indexing if it doesn't, and says what differs. The model is not downloaded or checked against a known digest; it runs with tiles as well.

### Add faces to photos other devices indexed

Files that an Ente app already indexed keep the faces it found. With `--override`, `ml index` also looks for faces in those files you own, as above, and adds the faces it finds to theirs:

```sh
ente photos ml index --override
```

```
Indexing 6022 files.
Preparing the machine learning models.
Added 1342 faces to 5990 files other devices indexed.
Indexed 32 files with CoreML, finding 41 faces.
Already indexed: 0 files.
```

`--override` only adds faces. A face already there keeps its ID, box, landmarks, embedding, blur and score, so the people you named keep all their faces; a new face that overlaps one of them is left out. If the earlier result said the photo has no faces, that entry goes when faces are found. Search by description is not changed. Each file needs its original downloaded and the faces looked for again, so a first `--override` run takes about as long as indexing the library.

The results record which face detector looked at the file (`cliEnhance` in the file's machine learning data, which the apps ignore and keep). Running `--override` again skips the files that are done, even on another computer; with another `--face-detector`, it goes through them again, still only adding faces. If an app indexes a file again later and leaves the record out, the next `--override` run looks at that file again.

A file whose saved face results are for an image of another size, for example because another app read the photo's orientation differently, is left as it was; the summary counts these files. The apps read at most about 450 faces of a file, so if runs with several face detectors would add more, the file is left as it was and listed as failed (`the machine learning result is too large`). `--override` does not change files others share with you.

### Run on an NVIDIA GPU

On Linux on x64 with an NVIDIA GPU, `--cuda` runs the models with CUDA:

```sh
ente photos ml index --cuda
```

The first run with `--cuda` downloads Microsoft's ONNX Runtime build with CUDA, about 450 MB, and keeps it next to the usual one; runs without `--cuda` keep using the usual one and never download it. The models and results are the same either way. The build needs the NVIDIA driver, the CUDA 12 runtime libraries (`libcudart.so.12`, cuBLAS, cuRAND and NVRTC) and cuDNN 9, and glibc 2.28 or later. If CUDA can't start, the run stops and shows ONNX Runtime's error, which names the missing library; it does not fall back to the CPU. Check what is installed with `nvidia-smi` and `ldconfig -p | grep -E "cudnn|cublas"`. `--cuda` cannot be combined with `--cpu`.

`--cuda` makes it practical to index a large library, or to run `--override` over it, on a rented GPU such as a Google Colab notebook. There, [build ente from source](./install.md#build-from-source), since the released Linux builds can't load the machine learning runtime:

```sh
apt-get install -y build-essential pkg-config libdbus-1-dev
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
source "$HOME/.cargo/env"
git clone https://github.com/ente/ente.git && cd ente/rust
cargo install --locked --path apps/cli --root /content/ente-cli
export PATH="/content/ente-cli/bin:$PATH"
```

A notebook has no credential store, so set up the CLI home and vault key as on any [headless machine](./accounts.md#set-up-a-headless-machine), log in, then run:

```sh
ente photos ml index --cuda --override
```

Linux x64 builds include CUDA support, so no extra build option is needed. If a Colab image lacks a CUDA or cuDNN library, install it with `pip install nvidia-cudnn-cu12 nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 nvidia-curand-cu12 nvidia-cuda-nvrtc-cu12` and add the `lib` folders of those packages to `LD_LIBRARY_PATH`. To avoid downloading the models and runtime in every session, point the CLI home at Google Drive with `ENTE_CLI_HOME`. Markers are saved with each file's results on your account, so a new session skips the files that are done.

To index your photos there, the CLI decrypts them on that machine, as it does on your computer; with Colab, that is a machine run by Google. Log out (`ente account logout`) when you're done.

### Add the text in photos to their captions

With `--ocr`, `ml index` also reads the text in your photos, such as signs, documents and screenshots, and adds it to their captions. Every Ente app shows captions and finds photos by them, so you can search for a word in a photo:

```sh
ente photos ml index --ocr
```

The text goes after your own caption and a blank line, in a section that starts with `Text in photo: `, with the lines of text joined by ` · `:

```
Trip

Text in photo: BAKERY · OPEN DAILY
```

Only text read with confidence counts, and a photo needs at least 4 letters or digits of it to get a section. Captions in the apps hold up to 5,000 characters, so long text is shortened at a word and ends with `…`; a caption that is already that long is left as it is. Your own caption is never changed.

Each photo is read once, and the results record it (`cliEnhance` in the file's machine learning data, which the apps ignore), so later runs, also on another computer, skip it. If you delete or edit the section, it stays that way. `--ocr` reads photos and Live Photos you own, whether they were indexed already or not, but not videos, and never changes photos others share with you. The first run with `--ocr` downloads the text recognition models, about 23 MB, and reads every photo you own once, which needs its original downloaded.

Captions sync like any other edit, so the apps show them on all your devices. Saving a caption changes the file, so after the first large run the apps sync many files.

### Pets

`ml index --pets` also looks for pets. It downloads about 50 MB of extra models, and goes through files that are already indexed once more. Pet results stay on this device: they are not saved to your account and the Ente apps do not show them. `ml status` counts the files covered, and `ml export` adds `petFaces` and `petBodies` to their lines.

## Export machine learning data

```sh
ente photos ml export > ml.jsonl
ente photos ml export --album Holidays --embeddings > holidays.jsonl
ente photos ml export --embeddings --embedding-format float32 > ml.jsonl
```

`ml export` writes the faces and people the Ente apps found in your photos and videos, and on request their embeddings, to stdout as JSON Lines: one JSON object per file, ordered by file ID. A file has a line when it has face or CLIP results or people assigned to it. Messages go to stderr, including how many files and faces were exported. A line looks like this, spread over several lines here for reading:

```json
{
    "fileId": "1042",
    "people": [{ "id": "cgroup_1", "name": "Ada", "hidden": false }],
    "faces": [
        {
            "faceId": "1042_41000_22000_53000_38000",
            "person": { "id": "cgroup_1", "name": "Ada", "hidden": false },
            "box": { "x": 0.41, "y": 0.22, "width": 0.12, "height": 0.16 },
            "landmarks": [
                { "x": 0.44, "y": 0.26 },
                { "x": 0.49, "y": 0.26 },
                { "x": 0.47, "y": 0.3 },
                { "x": 0.45, "y": 0.33 },
                { "x": 0.49, "y": 0.33 }
            ],
            "score": 0.92,
            "blur": 143.2
        }
    ]
}
```

- `fileId` is the file's ID, as `file list` shows it and as `ente.fileID` in the metadata files of `photos export`.
- `people` lists the named people assigned to the file in Ente Photos, through one of its faces or by hand, with `id`, `name` and `hidden` as in `people list`. People you hid or ignored in the app keep their name and have `hidden` set to `true`.
- `faces` lists the faces the Ente apps detected: `faceId`, `person` (`null` when the face is not assigned to a named person), `box` (`x`, `y`, `width`, `height`), `landmarks` (`x`, `y` of the eyes, the nose and the corners of the mouth), the detection `score` and `blur`, where lower values mean a blurrier face. Coordinates are fractions of the image's width and height, measured from the top left. `faces` is `[]` when no face was found and `null` when the file has no usable face results.
- `petFaces` and `petBodies` appear only for files that [`ml index --pets`](#pets) covered on this device: arrays of `id`, `species` (in `petFaces`, `0` for a dog and `1` for a cat; in `petBodies`, `16` for a dog and `15` for a cat), `score` and `detection`, with the box and, for faces, the landmarks.

`--embeddings` adds an `embedding` to each face and a `clip` object with an `embedding` to each line, or `"clip":null` without CLIP results. Face embeddings are what the Ente apps compare to recognize people, and CLIP embeddings what magic search compares with your search text. By default each embedding is int8: an object with `scale` and `values`, integers from -127 to 127 that approximate the original when multiplied by `scale`. `--embedding-format float32` writes each embedding as an array of numbers instead, the values the Ente apps stored, about three times larger.

Like Discover, `ml export` uses the machine learning results saved for your files and downloads them the same way, reads the people saved in Ente Photos, and needs machine learning to be on for your account. It covers files you own, including files in hidden albums; files others share with you are not included. Faces are linked only to people with a name; groups of faces you have not named are not included; list them with [`people clusters`](#group-faces-and-name-people). If a file cannot be read, the server could not return its results, or they cannot be converted to the export format, the CLI reports that file; it also reports person records it cannot read. If selected files are still missing after a failed download request, it reports how many. In each case it still writes the other files and exits with an error; later runs try failed downloads again. If people cannot be refreshed, the command stops before writing anything.

## Check storage and file count

```sh
ente photos usage
```

```
Email   alice@example.com
Total   20 GB
Used    3.61 GB
Free    16.39 GB
Plan    10 GB
Status  active
Bonus   10 GB
Files   339
Family  none
```

`Total` is the plan plus bonuses such as referrals, `Used` and `Files` are what Photos holds, and `Status` says whether the plan is active or expired. In a family the plan and total are the family admin's, and `Family` lists its members, followed by the shared totals and your own limit when the admin has set one. With `--json`, each member has a `status` of `admin`, `member` or `invited`.

## Read as JSON

Lists return arrays and `view` returns one object. IDs are strings; timestamps are RFC 3339 strings in UTC. `dateTime` is the exception: it is on the photo's own clock and has no timezone.

| Command                                         | Fields                                                                                                                                                                                                                                                                                                    |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `album list`, `album view`                      | `id`, `name`, `type` (`album`, `folder`, `favorites`, `uncategorized`, `defaultHidden`, `quicklink`), `visibility` (`visible`, `archived`, `hidden`), `ownerId`, `updatedAt`                                                                                                                              |
| `file list`, `file view`                        | `id`, `name`, `type` (`image`, `video`, `livephoto`), `ownerId`, `albumIds`, `createdAt`, `updatedAt`; nullable `modifiedAt`, `location` (`latitude`, `longitude`), `caption`, `hash`, `dateTime`, `offsetTime`, `visibility`, `durationSeconds`, `width`, `height` (pixels), `sizeBytes`                 |
| `file download`                                 | `id`, `output`, `bytes`                                                                                                                                                                                                                                                                                   |
| `duplicates list`                               | `id`, `sizeBytes`, `reclaimableBytes`, `retainedId`, `files` (`id`, `name`, `albums`: `id`, `name`). `sizeBytes` is the stored encrypted size of one copy; `reclaimableBytes` is the total for the extra copies in that group.                                                                            |
| `duplicates remove`                             | `dryRun`, `groupIds`, `retainedIds`, `trashIds`, `reclaimableBytes` (total across selected groups). IDs are strings and byte counts are integers; `trashIds` contains planned removals in a dry run and completed removals otherwise.                                                                     |
| `album pending list`                            | The fields of `file list` and nullable `uploadedAt`; `albumIds` contains the album being reviewed.                                                                                                                                                                                                        |
| `album pending approve`, `album pending reject` | `dryRun`, `action` (`approve` or `reject`), `albumId`, `fileIds`. `fileIds` contains the selected uploads.                                                                                                                                                                                                |
| `place list`                                    | `name`, `country`, `countryCode`, `latitude` and `longitude` (the city's position), `fileCount`                                                                                                                                                                                                           |
| `place list --countries`                        | `name`, `code`, `fileCount`                                                                                                                                                                                                                                                                               |
| `people list`                                   | `id`, `name`, `hidden` (boolean), `fileCount`                                                                                                                                                                                                                                                             |
| `people clusters`                               | `id`, `faceCount`, `fileCount`, `newestFileId`; with `--crop`, nullable `crop` (the path of the image)                                                                                                                                                                                                    |
| `discover list`                                 | `name`, `fileCount`                                                                                                                                                                                                                                                                                       |
| `similar list`                                  | `tier` (`close`, `similar`, `related`), `distance`, `sizeBytes`, `files` (`id`, `name`, `createdAt`, `favorite`; nullable `dateTime`, `sizeBytes`). `distance` is the largest distance between the photo the group was formed around and the others; `sizeBytes` is the total for the files in the group. |
| `rewind`                                        | `year`, `mlCoveragePercent` (nullable), `chapters`; see [Summarize a year with Rewind](#summarize-a-year-with-rewind)                                                                                                                                                                                     |
| `memories list`                                 | `title`, `type` (`onThisDay`, `people`, `trip`, `theme`, `time`, `yearsAgo`), `files` (`id`, `name`, `createdAt`; nullable `dateTime`)                                                                                                                                                                    |
| `ml export`                                     | JSON Lines on stdout; see [Export machine learning data](#export-machine-learning-data)                                                                                                                                                                                                                   |
| `ml enable`, `ml disable`                       | `enabled`, `changed` (`false` when the setting was already that way)                                                                                                                                                                                                                                      |
| `ml index`                                      | `complete`, `stopped` (nullable), counts and `accelerator` (nullable); see [Failed files and network errors](#failed-files-and-network-errors)                                                                                                                                                            |
| `ml status`                                     | `files`, `indexed`, `waiting`, `failed`, `petsIndexed`, `faces`, `clusters`, `namedPeople`, `failures` (`fileId`, `reason`, `failedAt`)                                                                                                                                                                   |
| `ml cluster`                                    | `complete`, `faces`, `clusteredFaces`, `peopleUpdated`, `peopleConflicts`, `unnamedClusters`                                                                                                                                                                                                              |
| `ml search`                                     | The fields of `file list` and `score`                                                                                                                                                                                                                                                                     |
| `usage`                                         | `email`, `planExpiresAt`, `planActive`, `totalBytes`, `usedBytes`, `freeBytes`, `planBytes`, `bonusBytes`; nullable `files`, `family` (`usedBytes`, `storageBytes`, `members`: `id`, `email`, `status`, `admin`, `usedBytes`, `storageLimitBytes`)                                                        |
| `upload`                                        | `dryRun`, `complete`, `stopped` (nullable), `albums`, `files`, `skipped`, `hidden`, `links`, `failures`; see [Upload a folder](#upload-a-folder)                                                                                                                                                          |
| `export`                                        | See [Automation](./automation.md#export-summary)                                                                                                                                                                                                                                                          |

## Read offline

`album list`, `album view`, `file list`, `file view`, `duplicates list`, `place list`, `people list`, `people clusters`, `discover list`, `similar list`, `ml export`, `ml status`, `ml search`, `rewind` and `memories list` work with `--offline` using the metadata an earlier online run synced. An online `album list` syncs albums only; run `file list` online for each album whose files you want to read offline, or `duplicates list` to sync albums needed for duplicate detection, including hidden memberships. Places also need the location data that an earlier online `place list`, `--place` or `--country` downloaded. People need an earlier online `people list` or `--person`, Discover an earlier online `discover list` or `--discover`, and similar photos the people and machine learning data that an online `similar list` syncs, or that `people list` and `discover list` sync together. `ml export`, `ml status` and `people clusters` need the people and machine learning data that an earlier online run of one of them synced, or that `people list` and `discover list` sync together. `ml search` needs that machine learning data and the text model that an earlier online `ml search` downloaded. Rewind needs the location data and the people and machine learning data that an earlier online `rewind` synced; if that run had machine learning off, Rewind leaves out the chapters that need it. `memories list` needs the same data, synced by an earlier online `memories list` or `rewind`; without machine learning data, it leaves out memories of people and themes. Export, download, duplicate removal, pending uploads, usage, `ml index`, `ml cluster`, `ml enable`, `ml disable` and `people clusters --crop` need the network.

## Limits

- The CLI uploads files and folders from your disk. It does not read zip files or XMP sidecars, and it uploads only to albums you own.
- The CLI reviews pending uploads but cannot turn Require approval on or off for a link; use the Ente Photos app.
- An export processes up to 16 files at once; change that with `--jobs N`.
- A non-empty destination must already be an export.
