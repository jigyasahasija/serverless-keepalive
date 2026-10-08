// Lists the current page's sections under its entry in the sidebar.
(function () {
  var active = document.querySelector('.site-nav a[aria-current="page"]');
  var headings = document.querySelectorAll('main h2[id]');
  if (!active || headings.length < 2) return;

  var list = document.createElement('ul');
  list.className = 'nav-sections';
  headings.forEach(function (heading) {
    var item = document.createElement('li');
    var link = document.createElement('a');
    link.href = '#' + heading.id;
    link.textContent = heading.textContent;
    item.appendChild(link);
    list.appendChild(item);
  });
  active.parentNode.appendChild(list);
})();
