# W10b: export PWML for PathBank accessions straight from the PathBank database with PathWhiz's own
# SuperPathwayVisualization#to_pwml (the exporter that makes PathBank's PWML downloads).
# Run by scripts/webserver/export_pathbank_pwml.py inside the PathWhiz container:
#   bundle exec rails runner /work/pathbank_to_pwml.rb       (ids in /work/ids.txt, files into /out)
# Read-only: the MySQL session is set READ ONLY first and nothing is saved.
require 'json'

ActiveRecord::Base.connection.execute("SET SESSION TRANSACTION READ ONLY")
ids = File.read("/work/ids.txt").split.select { |i| i =~ /\APW\d{6,7}\z/ }
# FU-1: query cache on (N+1 lookups, same output, ~4x faster; W10b profile)
ActiveRecord::Base.cache do
ids.each do |pw|
  out = "/out/#{pw}.pwml"
  next if File.exist?(out) && File.size(out) > 0 && ENV["FORCE"].nil?
  t = Time.now
  begin
    spv = SuperPathwayVisualization.find_by_pw_id(pw)
    if spv.nil?
      puts "PWRES " + { pw: pw, ok: false, err: "not found" }.to_json
      next
    end
    xml = spv.to_pwml
    File.open(out + ".tmp", "wb") { |f| f.write(xml) }
    File.rename(out + ".tmp", out)
    puts "PWRES " + { pw: pw, ok: true, bytes: xml.bytesize, secs: (Time.now - t).round(1) }.to_json
  rescue Exception => e
    puts "PWRES " + { pw: pw, ok: false, err: e.class.to_s + ": " + e.message[0, 160].gsub(/[\r\n]+/, " ") }.to_json
  end
  STDOUT.flush
end
end
