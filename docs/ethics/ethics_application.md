# Application to the Institute Ethics Committee: filming road traffic for a research dataset

Draft, 23 Dec 2026.

**For the team, before sending:**
- Fill in everything in [square brackets].
- If the institute has its own form, copy these sections into it.
- Attach the permission letter (`site_permission_letter.md`) and the site notice (`site_notice.md`).
- Delete this box.

## 1. Summary

We want to film road traffic at 2–3 busy junctions in [city], from fixed, raised spots, for a research dataset about road safety. The study asks how often two-wheelers, cyclists and pedestrians are missed by computer-vision systems when a bus or truck hides them, and how to measure that.

- **What we record:** vehicles and road users from above. Nobody is approached or recruited.
- **Main privacy risk:** faces and number plates could appear in the raw video.
- **How we reduce it:**
  - The camera is high up.
  - Raw footage stays on an encrypted drive.
  - Faces and plates are blurred before anything leaves the team.
  - Nothing is used to identify anyone.

## 2. Investigators

| Role | Name | Department | Contact |
|---|---|---|---|
| Student investigator | [name] | [department] | [email] |
| Student investigator | [name] | [department] | [email] |
| Faculty contact, if the institute requires one | [name] | [department] | [email] |

## 3. What we will record

- **Where:** 2–3 junctions in [city]. Each spot is on the second floor or higher of a building, or on a foot-over-bridge. We will have written permission from each owner or authority (letter attached).
- **When:** busy hours, in sessions of 5–10 minutes, on [number] days between [start date] and [end date]. We film by day, and at night only at well-lit junctions.
- **How:** one camera or phone on a tripod or clamp. 1080p, 30 frames per second, no zoom. **Audio is switched off**, or removed straight after copying.
- **How much:**
  - at most [about 3 hours] of raw video in total;
  - one 30–60 second pilot clip first;
  - then enough 30–60 second clips to hold about 150 moments when a road user passes behind a bus or truck. The pilot shows how many minutes of video that takes.
- **Not filmed:**
  - police, military or notified prohibited places;
  - private property beyond the road;
  - interiors.
- **No drones.**

## 4. Who appears

People using the road: drivers, riders, cyclists and pedestrians who happen to pass the junction.
- They are not approached or recruited.
- They are not asked to do anything.
- Nobody is singled out or followed beyond the junction.
- From the planned camera height, faces and number plates are usually too small to read. Some may still be readable near the camera.

## 5. Risks and how we reduce them

| Risk | What we do |
|---|---|
| Privacy: faces and number plates | <ul><li>A high viewpoint.</li><li>Raw footage on an encrypted drive that only the listed team members can open.</li><li>Raw footage is never uploaded to public or third-party sites.</li><li>Annotation is done on team computers, or on a labelling server the team runs itself. If a hosted service is ever needed, the frames are blurred first.</li><li>Faces and plates are blurred with EgoBlur (Raina et al., 2023) before anything leaves the team. A team member checks a sample of the blurred frames by hand.</li></ul> |
| Identification | <ul><li>We never try to identify anyone.</li><li>We do not link the video to any other data.</li><li>We do not read or record number plates.</li><li>The released data is licensed for research only, and its terms forbid re-identification.</li></ul> |
| Someone does not want to be filmed | <ul><li>Notices at each site (attached) say what is happening and whom to contact.</li><li>If anyone objects, we stop.</li><li>On request we delete the segment in which that person appears.</li></ul> |
| Safety of the team | <ul><li>Two people per session.</li><li>We stay behind railings.</li><li>Nothing is placed on the road or the footpath.</li><li>We do not block anyone's way.</li></ul> |
| Concern from the public or the police | <ul><li>We tell the local traffic police before filming.</li><li>We carry the institute's letter and the owner's permission.</li><li>We leave if asked.</li></ul> |

## 6. Consent

We ask the committee to **waive individual consent**, for these reasons:
- the recordings are made in public places;
- the risk is minimal, and nobody is approached;
- asking every passer-by is not practical, and approaching them would itself be more intrusive;
- identities are removed before anything is shared;
- notices at each site give people a way to object, and we honour every objection.

## 7. Data management

- **Storage:**
  - Raw footage lives on [one encrypted external drive and one encrypted backup] kept by [name].
  - Access is limited to the investigators in Section 2.
  - Nothing raw goes to cloud storage.
- **Processing:**
  - Faces and plates are blurred first.
  - Then boxes and track identities are labelled for vehicles and road users.
  - Labels never include names, plates or any other identity.
- **What may be released:**
  - blurred clips or frames;
  - the box and identity labels;
  - code.

  These are released under a research-only licence [for example CC BY-NC 4.0, plus terms that forbid re-identification]. The exact site is given only as "a junction in [city]".
- **What is never released:** raw or unblurred footage, and the filming log.
- **Retention:** raw footage is deleted [one year after the dataset is released, or as institute policy requires], whichever is earlier.

## 8. Law and policy

We will follow the Digital Personal Data Protection Act, 2023, and the DPDP Rules, 2025, as they come into force, together with institute policy.

Section 17(2)(b) of the Act concerns processing for research, archiving or statistical purposes. The data must not be used to take any decision about a particular person, and the processing must follow the standards the DPDP Rules, 2025 set for research (in their Second Schedule). Our use fits that description.

We ask the committee to confirm how the institute applies these provisions, and whether any further step is needed.

## 9. Benefits

- Two-wheelers and pedestrians hidden behind buses and trucks are at high risk on Indian roads.
- Traffic-analysis systems often lose them.
- The dataset and the study will measure how often this happens and help build systems that miss fewer people.
- Results will be published in a research paper, and the blurred dataset will be shared for research.

## 10. Timeline

1. Ethics approval or exemption.
2. Written permission from the owners of the filming spots, and a note to the traffic police.
3. One pilot session, to check how many hours labelling takes and how many events a minute of video contains.
4. The main filming, on [dates].
5. Blurring, labelling, analysis and the paper, by [month, year].

## Attachments

- `site_permission_letter.md`: letter to each owner or authority.
- `site_notice.md`: the notice put up at each site, in English and Hindi.
- The filming and labelling rules, Steps 1–2 of `docs/v2_annotation_guide.md`.
