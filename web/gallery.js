function createGallery() {
  const bar = document.createElement('fieldset');
  bar.id = 'samples';
  bar.disabled = true;
  const track = document.createElement('div');
  track.id = 'sampleStrip';
  track.style.setProperty('--photos', 'url("' + thumbnails + '")');
  const selected = options.get('sample');
  const initial = photos.find(photo => photo.id === selected) || photos[0];
  let pending = null;

  function step(delta) {
    const index = photos.indexOf(pending || state.example);
    const from = index < 0 ? (delta > 0 ? -1 : 0) : index;
    return (from + delta + photos.length) % photos.length;
  }
  function arrow(delta) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'sample-arrow';
    button.innerHTML = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="m9 5 7 7-7 7"/></svg>';
    button.onclick = () => chooseSample(photos[step(delta)]);
    return button;
  }
  const prev = arrow(-1), next = arrow(1);
  const buttons = photos.map((photo, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.sample = photo.id;
    button.setAttribute('aria-pressed', 'false');
    button.style.backgroundPosition = (i % 4) * 100 / 3 + '% ' + Math.floor(i / 4) * 100 / 3 + '%';
    button.append(document.createElement('span'));
    button.onclick = () => chooseSample(photo);
    track.append(button);
    return button;
  });
  bar.append(prev, track, next);
  byId('stage').before(bar);

  function translate() {
    bar.setAttribute('aria-label', t('示例照片', 'Example photos'));
    prev.title = t('上一张示例', 'Previous example');
    next.title = t('下一张示例', 'Next example');
    prev.setAttribute('aria-label', prev.title);
    next.setAttribute('aria-label', next.title);
    for (const [i, button] of buttons.entries()) {
      const name = t(photos[i].zh, photos[i].en);
      button.firstChild.textContent = name;
      button.setAttribute('aria-label', (i + 1) + ' / ' + photos.length + ' · ' + name);
    }
  }
  function title(photo) {
    return t(photo.zh, photo.en) + ' · ' + (photos.indexOf(photo) + 1) + ' / ' + photos.length;
  }
  function loading(photo) {
    pending = photo;
    const button = buttons[photos.indexOf(photo)];
    button.setAttribute('aria-busy', 'true');
    reveal(button);
  }
  function reveal(button) {
    // Scroll just the thumbnail strip. Keep the user's view of the photo in place.
    const b = button.getBoundingClientRect(), r = track.getBoundingClientRect();
    if (b.left < r.left || b.right > r.right)
      track.scrollLeft += (b.left + b.right - r.left - r.right) / 2;
  }
  if (window.ResizeObserver) new ResizeObserver(() => {
    const button = buttons[photos.indexOf(pending || state.example)];
    if (button) reveal(button);
  }).observe(track);
  function cancel() {
    if (pending) buttons[photos.indexOf(pending)].removeAttribute('aria-busy');
    pending = null;
  }
  function sync(photo) {
    cancel();
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(photos[i] === photo)));
    if (photo) {
      byId('photoAuthor').textContent = photo.author;
      byId('photoLink').href = 'https://commons.wikimedia.org/wiki/File:' + encodeURIComponent(photo.commons.replaceAll(' ', '_'));
    }
    const url = new URL(location.href);
    if (photo && photo !== photos[0]) url.searchParams.set('sample', photo.id);
    else url.searchParams.delete('sample');
    if (location.href !== url.href) {
      try { history.replaceState(history.state, '', url); } catch { /* Embedded preview. */ }
    }
  }
  track.onkeydown = event => {
    const index = buttons.indexOf(event.target);
    if (index === -1) return;
    const size = buttons.length;
    const keys = {ArrowLeft: (index + size - 1) % size, ArrowRight: (index + 1) % size, Home: 0, End: size - 1};
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    const target = buttons[keys[event.key]];
    target.focus({ preventScroll: true });
    target.click();
  };
  return { bar, first: photos[0], initial, loading, cancel, sync, translate, title };
}
