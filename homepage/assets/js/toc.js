// Builds the "Contents" list at the top of a report from its h2 headings.
(function () {
  var box = document.getElementById('contents');
  var headings = document.querySelectorAll('main h2[id]');
  if (!box || headings.length < 2) return;

  var label = document.createElement('p');
  label.textContent = 'Contents';
  var list = document.createElement('ul');
  headings.forEach(function (heading) {
    var item = document.createElement('li');
    var link = document.createElement('a');
    link.href = '#' + heading.id;
    link.textContent = heading.textContent;
    item.appendChild(link);
    list.appendChild(item);
  });
  box.appendChild(label);
  box.appendChild(list);
  box.hidden = false;
})();
